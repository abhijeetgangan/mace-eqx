import multiprocessing
import queue
import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Iterator

import ase
import ase.db
import ase.io
import jax
import jraph
import matscipy.neighbours
import numpy as np
import yaml
from ase.calculators.calculator import PropertyNotImplementedError
from ase.geometry import complete_cell
from tqdm import tqdm


def atomic_numbers_to_indices(atomic_numbers: list[int]) -> dict[int, int]:
    return {n: i for i, n in enumerate(sorted(atomic_numbers))}


def preprocess_graph(
    atoms: ase.Atoms,
    atom_indices: dict[int, int],
    cutoff: float,
    targets: bool = True,
) -> dict[str, Any]:
    cell = np.asarray(complete_cell(atoms.cell), dtype=np.float32)
    src, dst, shifts = matscipy.neighbours.neighbour_list(
        "ijS",
        positions=atoms.positions,
        cell=cell,
        pbc=atoms.pbc,
        cutoff=cutoff,
    )
    graph = {
        "n_node": np.array([len(atoms)], dtype=np.int32),
        "n_edge": np.array([len(src)], dtype=np.int32),
        "senders": src.astype(np.int32),
        "receivers": dst.astype(np.int32),
        "species": np.asarray(
            [atom_indices[n] for n in atoms.get_atomic_numbers()],
            dtype=np.int32,
        ),
        "positions": atoms.positions.astype(np.float32),
        "shifts": shifts.astype(np.float32),
        "cell": cell,
    }
    if targets:
        graph["forces"] = atoms.get_forces().astype(np.float32)
        graph["energy"] = np.array([atoms.get_potential_energy()], dtype=np.float32)
        try:
            graph["stress"] = atoms.get_stress(voigt=False).astype(np.float32)
        except PropertyNotImplementedError:
            pass
    return graph


def dict_to_graphstuple(graph: dict[str, Any]) -> jraph.GraphsTuple:
    return jraph.GraphsTuple(
        n_node=graph["n_node"],
        n_edge=graph["n_edge"],
        nodes={
            "species": graph["species"],
            "positions": graph["positions"],
            "forces": graph.get("forces"),
        },
        edges={"shifts": graph["shifts"]},
        senders=graph["senders"],
        receivers=graph["receivers"],
        globals={
            "cell": graph["cell"][None, ...],
            "energy": graph.get("energy"),
            "stress": graph["stress"][None, ...] if graph.get("stress") is not None else None,
        },
    )


class Dataset(ABC):
    atomic_indices: dict[int, int]

    def __init__(self, backend: str = "jax"):
        self.backend = backend

    @abstractmethod
    def __len__(self) -> int: ...

    @abstractmethod
    def _get_graph_dict(self, idx: int) -> dict[str, Any]: ...

    def __getitem__(self, idx: int):
        graph = self._get_graph_dict(idx)
        if self.backend == "jax":
            return dict_to_graphstuple(graph)
        return graph

    def split(self, valid_frac: float, seed: int = 42) -> tuple["IndexDataset", "IndexDataset"]:
        perm = np.random.default_rng(seed).permutation(len(self))
        n_train = int(round(len(self) * (1.0 - valid_frac)))
        return IndexDataset(self, perm[:n_train]), IndexDataset(self, perm[n_train:])


class IndexDataset(Dataset):
    def __init__(self, base: Dataset, indices: np.ndarray):
        super().__init__(backend=base.backend)
        self.base = base
        self.indices = np.asarray(indices, dtype=int)
        self.atomic_indices = base.atomic_indices

    def __len__(self) -> int:
        return int(self.indices.size)

    def _get_graph_dict(self, idx: int) -> dict[str, Any]:
        return self.base._get_graph_dict(int(self.indices[idx]))


def shard_dataset_by_process(
    dataset: Dataset,
    *,
    process_index: int,
    process_count: int,
) -> IndexDataset:
    """Shard a dataset into equal-length process slices.

    The tail is dropped when `len(dataset)` is not divisible by `process_count`
    so every process runs the same number of training batches and collectives.
    """
    if process_count < 1:
        raise ValueError("process_count must be at least 1.")
    if not 0 <= process_index < process_count:
        raise ValueError("process_index must satisfy 0 <= process_index < process_count.")

    usable_length = len(dataset) - (len(dataset) % process_count)
    indices = np.arange(usable_length, dtype=int)[process_index::process_count]
    if indices.size == 0:
        raise ValueError(
            f"Process shard is empty for dataset length {len(dataset)} and "
            f"process_count {process_count}."
        )
    return IndexDataset(dataset, indices)


class ConcatDataset(Dataset):
    def __init__(self, datasets: list[Dataset]):
        if not datasets:
            raise ValueError("ConcatDataset requires at least one dataset.")
        super().__init__(backend=datasets[0].backend)
        self.datasets = datasets
        self.atomic_indices = datasets[0].atomic_indices
        self.cumulative_lengths = np.cumsum([len(ds) for ds in datasets])

    def __len__(self) -> int:
        return int(self.cumulative_lengths[-1])

    def _get_graph_dict(self, idx: int) -> dict[str, Any]:
        dataset_idx = int(np.searchsorted(self.cumulative_lengths, idx, side="right"))
        if dataset_idx > 0:
            idx -= int(self.cumulative_lengths[dataset_idx - 1])
        return self.datasets[dataset_idx]._get_graph_dict(idx)


class AseDBDataset(Dataset):
    def __init__(
        self,
        file_path: str | Path,
        atomic_numbers: list[int],
        cutoff: float = 5.0,
        backend: str = "jax",
    ):
        super().__init__(backend=backend)
        self.atomic_indices = atomic_numbers_to_indices(atomic_numbers)
        self.file_path = Path(file_path)
        self.cutoff = cutoff
        if self.file_path.is_dir():
            files = sorted(self.file_path.rglob("*.aselmdb"))
            if not files:
                files = sorted(self.file_path.rglob("*.db"))
        else:
            files = [self.file_path]
        self.dbs = [ase.db.connect(path, readonly=True, use_lock_file=False) for path in files]
        self.db_ids = [db.ids for db in self.dbs]
        self.cumulative_lengths = np.cumsum([len(ids) for ids in self.db_ids])

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state.pop("dbs", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        if self.file_path.is_dir():
            files = sorted(self.file_path.rglob("*.aselmdb"))
            if not files:
                files = sorted(self.file_path.rglob("*.db"))
        else:
            files = [self.file_path]
        self.dbs = [ase.db.connect(path, readonly=True, use_lock_file=False) for path in files]

    def __len__(self) -> int:
        return int(self.cumulative_lengths[-1])

    def _get_graph_dict(self, idx: int) -> dict[str, Any]:
        db_idx = int(np.searchsorted(self.cumulative_lengths, idx, side="right"))
        if db_idx > 0:
            idx -= int(self.cumulative_lengths[db_idx - 1])
        atoms = self.dbs[db_idx]._get_row(self.db_ids[db_idx][idx]).toatoms()
        return preprocess_graph(atoms, self.atomic_indices, self.cutoff, targets=True)


class ExtXYZDataset(Dataset):
    def __init__(
        self,
        file_path: str | Path,
        atomic_numbers: list[int],
        cutoff: float = 5.0,
        backend: str = "jax",
        index: str = ":",
    ):
        super().__init__(backend=backend)
        self.atomic_indices = atomic_numbers_to_indices(atomic_numbers)
        self.file_path = Path(file_path)
        self.cutoff = cutoff
        frames: Any = ase.io.read(self.file_path, index=index)
        if isinstance(frames, list):
            for frame in frames:
                assert isinstance(frame, ase.Atoms)
            self.frames = frames
        else:
            assert isinstance(frames, ase.Atoms)
            self.frames = [frames]

    def __len__(self) -> int:
        return len(self.frames)

    def _get_graph_dict(self, idx: int) -> dict[str, Any]:
        return preprocess_graph(self.frames[idx], self.atomic_indices, self.cutoff, targets=True)


def _dataloader_worker(dataset: Dataset, index_queue, output_queue) -> None:
    while True:
        index = index_queue.get()
        if index is None:
            break
        try:
            output_queue.put((int(index), dataset[int(index)]))
        except Exception as exc:
            output_queue.put((int(index), exc))


class DataLoader:
    def __init__(
        self,
        dataset: Dataset,
        max_n_nodes: int,
        max_n_edges: int,
        avg_n_nodes: float,
        avg_n_edges: float,
        batch_size: int = 1,
        n_graph: int | None = None,
        seed: int = 0,
        shuffle: bool = False,
        buffer_factor: float = 1.1,
        num_workers: int = 0,
        prefetch_factor: int = 2,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.idxs = np.arange(len(dataset))
        self.n_node = int(max(batch_size * avg_n_nodes * buffer_factor, max_n_nodes)) + 1
        self.n_edge = int(max(batch_size * avg_n_edges * buffer_factor, max_n_edges))
        self.n_graph = n_graph if n_graph is not None else batch_size + 1
        self.num_workers = max(0, int(num_workers))
        self.prefetch_factor = max(1, int(prefetch_factor))
        self.index_queue: Any = None
        self.output_queue: Any = None
        self.workers: list[Any] = []
        self._started = False
        self._iterator: Iterator[jraph.GraphsTuple] | None = None

    def _start_workers(self) -> None:
        if self._started or self.num_workers == 0:
            return
        context = multiprocessing.get_context("spawn")
        self.index_queue = context.Queue()
        self.output_queue = context.Queue()
        for _ in range(self.num_workers):
            worker = context.Process(
                target=_dataloader_worker,
                args=(self.dataset, self.index_queue, self.output_queue),
            )
            worker.daemon = True
            worker.start()
            self.workers.append(worker)
        self._started = True

    def close(self) -> None:
        if not self._started:
            return
        assert self.index_queue is not None
        for _ in self.workers:
            self.index_queue.put(None)
        for worker in self.workers:
            worker.join(timeout=1.0)
            if worker.is_alive():
                worker.terminate()
        self.workers = []
        self.index_queue = None
        self.output_queue = None
        self._started = False

    def __del__(self):
        self.close()

    def set_epoch(self, epoch: int) -> None:
        self.rng = np.random.default_rng(seed=hash((self.seed, epoch)) % 2**32)

    def make_generator(self):
        if self.num_workers == 0:
            idxs = self.rng.permutation(self.idxs) if self.shuffle else self.idxs
            for idx in idxs:
                yield self.dataset[int(idx)]
            return

        assert self.index_queue is not None
        assert self.output_queue is not None
        cache: dict[int, Any] = {}
        idx = 0
        prefetch_idx = 0
        idxs = self.rng.permutation(self.idxs) if self.shuffle else self.idxs

        while idx < len(idxs):
            prefetch_limit = min(
                len(idxs),
                idx + self.prefetch_factor * self.num_workers * self.batch_size,
            )
            while prefetch_idx < prefetch_limit:
                self.index_queue.put(int(idxs[prefetch_idx]))
                prefetch_idx += 1

            real_idx = int(idxs[idx])
            if real_idx in cache:
                item = cache.pop(real_idx)
            else:
                while True:
                    index, item = self.output_queue.get()
                    index = int(index)
                    if index == real_idx:
                        break
                    cache[index] = item
            if isinstance(item, Exception):
                raise item
            yield item
            idx += 1

    def __iter__(self):
        self._start_workers()
        self._iterator = jraph.dynamically_batch(
            self.make_generator(),
            n_node=self.n_node,
            n_edge=self.n_edge,
            n_graph=self.n_graph,
        )
        return self

    def __next__(self):
        assert self._iterator is not None
        return next(self._iterator)


class ParallelLoader:
    """Stack one dynamic batch per local device for pmap training."""

    def __init__(self, loader: DataLoader, num_devices: int):
        if num_devices < 1:
            raise ValueError("ParallelLoader requires at least one device.")
        self.loader = loader
        self.num_devices = int(num_devices)

    def __iter__(self):
        iterator = iter(self.loader)
        while True:
            try:
                batches = [next(iterator) for _ in range(self.num_devices)]
            except StopIteration:
                return
            yield jax.tree.map(lambda *xs: np.stack(xs), *batches)


def prefetch(loader, queue_size: int = 4):
    q: queue.Queue = queue.Queue(maxsize=queue_size)
    stop_event = threading.Event()

    def worker():
        try:
            for item in loader:
                if stop_event.is_set():
                    return
                q.put(item)
        except Exception as exc:
            q.put(exc)
        finally:
            q.put(None)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    try:
        while True:
            item = q.get()
            if item is None:
                return
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        stop_event.set()
        thread.join(timeout=1.0)


def average_atom_energies(dataset: Dataset) -> list[float]:
    counts = np.zeros((len(dataset), len(dataset.atomic_indices)), dtype=np.float64)
    energies = np.zeros((len(dataset),), dtype=np.float64)
    for i in tqdm(range(len(dataset)), total=len(dataset)):
        graph = dataset[i]
        species = np.asarray(graph.nodes["species"], dtype=np.int32)
        counts[i] = np.bincount(species, minlength=len(dataset.atomic_indices))
        energies[i] = float(np.asarray(graph.globals["energy"])[0])
    offsets, *_ = np.linalg.lstsq(counts, energies, rcond=None)
    idx_to_atomic_number = {v: k for k, v in dataset.atomic_indices.items()}
    atom_energies = {idx_to_atomic_number[i]: float(e0) for i, e0 in enumerate(offsets)}
    print("computed atom energies, add to config to avoid recomputing:")
    print(yaml.dump({"atom_energies": atom_energies}))
    return [float(x) for x in offsets]


def dataset_stats(dataset: Dataset, atom_energies: list[float]) -> dict[str, float | int]:
    atom_energies_array = np.asarray(atom_energies, dtype=np.float64)
    sum_energy_per_atom = 0.0
    sum_force_sq = 0.0
    num_force_components = 0
    sum_neighbors = 0.0
    sum_nodes = 0
    sum_edges = 0
    max_nodes = 0
    max_edges = 0

    for graph in tqdm(dataset, total=len(dataset)):
        n_node = int(np.asarray(graph.n_node)[0])
        n_edge = int(np.asarray(graph.n_edge)[0])
        species = np.asarray(graph.nodes["species"], dtype=np.int32)
        forces = np.asarray(graph.nodes["forces"], dtype=np.float64)
        energy = float(np.asarray(graph.globals["energy"])[0])

        graph_e0 = float(np.sum(atom_energies_array[species]))
        sum_energy_per_atom += (energy - graph_e0) / n_node
        sum_force_sq += float(np.sum(forces**2))
        num_force_components += forces.size
        sum_neighbors += n_edge / n_node
        sum_nodes += n_node
        sum_edges += n_edge
        max_nodes = max(max_nodes, n_node)
        max_edges = max(max_edges, n_edge)

    num_graphs = len(dataset)
    stats = {
        "shift": float(sum_energy_per_atom / num_graphs),
        "scale": float(np.sqrt(sum_force_sq / num_force_components)),
        "avg_n_neighbors": float(sum_neighbors / num_graphs),
        "avg_n_nodes": float(sum_nodes / num_graphs),
        "avg_n_edges": float(sum_edges / num_graphs),
        "max_n_nodes": int(max_nodes),
        "max_n_edges": int(max_edges),
    }
    print("computed dataset statistics, add to config to avoid recomputing:")
    print(yaml.dump(stats))
    return stats
