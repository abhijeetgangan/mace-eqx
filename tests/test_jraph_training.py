import os
import subprocess
import sys
import textwrap
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import skip_if_kernel_unavailable, small_model

cloudpickle = pytest.importorskip("cloudpickle")
jraph = pytest.importorskip("jraph")

from mace_eqx.data import (  # noqa: E402
    DataLoader,
    Dataset,
    ParallelLoader,
    shard_dataset_by_process,
)
from mace_eqx.jraph_utils import graph_targets, graphstuple_to_mace_batch  # noqa: E402
from mace_eqx.train import (  # noqa: E402
    init_jraph_optimizer,
    jraph_loss_fn,
    load_training_state,
    make_learning_rate_schedule,
    pmap_train_jraph_step,
    save_training_state,
    train_jraph_step,
    update_ema_model,
)
from mace_eqx.train_cli import (  # noqa: E402
    ProcessInfo,
    _distributed_runtime_config,
    _parse_local_device_ids,
    _replicate_for_devices,
    _write_jsonl,
)


def make_graph(
    *,
    positions=None,
    senders=None,
    receivers=None,
    shifts=None,
    cell=None,
    energy=0.0,
):
    positions = jnp.asarray(
        positions if positions is not None else [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
        jnp.float32,
    )
    senders = jnp.asarray(senders if senders is not None else [0, 1], jnp.int32)
    receivers = jnp.asarray(receivers if receivers is not None else [1, 0], jnp.int32)
    shifts = jnp.asarray(
        shifts if shifts is not None else np.zeros((senders.shape[0], 3)),
        jnp.float32,
    )
    cell = jnp.asarray(cell if cell is not None else np.eye(3), jnp.float32)
    return jraph.GraphsTuple(
        n_node=jnp.array([positions.shape[0]], jnp.int32),
        n_edge=jnp.array([senders.shape[0]], jnp.int32),
        nodes={
            "species": jnp.arange(positions.shape[0], dtype=jnp.int32) % 3,
            "positions": positions,
            "forces": jnp.zeros_like(positions),
        },
        edges={"shifts": shifts},
        senders=senders,
        receivers=receivers,
        globals={
            "cell": cell[None, ...],
            "energy": jnp.array([energy], jnp.float32),
            "stress": None,
        },
    )


class TinyGraphDataset(Dataset):
    atomic_indices = {1: 0}

    def __len__(self) -> int:
        return 4

    def _get_graph_dict(self, idx: int):
        del idx
        return {
            "n_node": np.array([2], dtype=np.int32),
            "n_edge": np.array([2], dtype=np.int32),
            "senders": np.array([0, 1], dtype=np.int32),
            "receivers": np.array([1, 0], dtype=np.int32),
            "species": np.array([0, 0], dtype=np.int32),
            "positions": np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float32),
            "shifts": np.zeros((2, 3), dtype=np.float32),
            "cell": np.eye(3, dtype=np.float32),
            "forces": np.zeros((2, 3), dtype=np.float32),
            "energy": np.array([0.0], dtype=np.float32),
        }


def test_graphstuple_adapter_uses_pbc_shifts():
    graph = make_graph(
        positions=[[0.0, 0.0, 0.0], [0.9, 0.0, 0.0]],
        senders=[0],
        receivers=[1],
        shifts=[[1.0, 0.0, 0.0]],
        cell=np.eye(3),
    )
    batch = graphstuple_to_mace_batch(graph)
    np.testing.assert_allclose(batch["edge_vectors"], jnp.array([[1.9, 0.0, 0.0]]))
    np.testing.assert_array_equal(batch["edge_mask"], jnp.array([True]))
    np.testing.assert_array_equal(batch["graph_node_counts"], jnp.array([2], jnp.int32))


def test_dynamic_padding_masks_padded_graph_nodes_and_edges():
    graph = make_graph(senders=[0], receivers=[1])
    padded = next(jraph.dynamically_batch(iter([graph]), n_node=4, n_edge=3, n_graph=2))
    batch = graphstuple_to_mace_batch(padded)
    targets = graph_targets(padded)
    np.testing.assert_array_equal(targets["graph_mask"], jnp.array([True, False]))
    assert targets["node_mask"].sum() == 2
    assert batch["edge_mask"].sum() == 1
    assert jnp.all(jnp.isfinite(batch["edge_vectors"]))


def test_masked_jraph_loss_ignores_padding():
    class ZeroModel:
        def __call__(self, batch):
            return jnp.zeros_like(batch["graph_node_counts"], dtype=jnp.float32), jnp.zeros(
                (batch["node_species"].shape[0], 3), dtype=jnp.float32
            )

    graph = make_graph(energy=0.0)
    padded = next(jraph.dynamically_batch(iter([graph]), n_node=4, n_edge=3, n_graph=2))
    loss, metrics = jraph_loss_fn(ZeroModel(), padded)
    assert float(loss) == 0.0
    assert float(metrics["energy_mae_per_atom"]) == 0.0
    assert float(metrics["force_mae"]) == 0.0


def test_training_state_roundtrip(tmp_path: Path):
    state_path = tmp_path / "state.pkl"
    save_training_state(
        state_path,
        {"model": 1},
        {"opt": 2},
        3,
        4.0,
        ema_model={"ema": 5},
        epoch=6,
        config={"x": 7},
    )
    state = load_training_state(state_path)
    assert state["model"] == {"model": 1}
    assert state["opt_state"] == {"opt": 2}
    assert state["step"] == 3
    assert state["best_val_loss"] == 4.0
    assert state["ema_model"] == {"ema": 5}
    assert state["epoch"] == 6
    assert state["config"] == {"x": 7}


def test_learning_rate_schedule_and_ema_update():
    schedule = make_learning_rate_schedule(
        learning_rate=1e-3,
        steps_per_epoch=2,
        n_epochs=4,
        warmup_epochs=1,
        warmup_factor=0.1,
        min_learning_rate=1e-5,
    )
    assert float(np.asarray(schedule(0))) <= float(np.asarray(schedule(2)))

    ema = small_model()
    model = eqx.tree_at(lambda m: m.embedding, ema, ema.embedding + 2.0)
    updated = update_ema_model(ema, model, decay=0.5)
    ema_leaves = jax.tree.leaves(eqx.filter(ema, eqx.is_inexact_array))
    model_leaves = jax.tree.leaves(eqx.filter(model, eqx.is_inexact_array))
    updated_leaves = jax.tree.leaves(eqx.filter(updated, eqx.is_inexact_array))
    for ema_leaf, model_leaf, updated_leaf in zip(ema_leaves, model_leaves, updated_leaves):
        np.testing.assert_allclose(updated_leaf, 0.5 * ema_leaf + 0.5 * model_leaf)


def test_jsonl_metrics_writer(tmp_path: Path):
    metrics_path = tmp_path / "metrics.jsonl"
    _write_jsonl(metrics_path, {"event": "train", "loss": jnp.array(1.0), "path": tmp_path})
    assert '"event": "train"' in metrics_path.read_text()
    assert '"loss": 1.0' in metrics_path.read_text()


def test_dataloader_worker_mode_batches_graphs():
    loader = DataLoader(
        TinyGraphDataset(),
        batch_size=2,
        shuffle=False,
        max_n_nodes=2,
        max_n_edges=2,
        avg_n_nodes=2.0,
        avg_n_edges=2.0,
        num_workers=2,
        prefetch_factor=1,
    )
    try:
        batch = next(iter(loader))
    finally:
        loader.close()
    assert int(jraph.get_graph_padding_mask(batch).sum()) == 2
    assert batch.nodes["species"].shape[0] >= 4


def test_shard_dataset_by_process_drops_tail_for_equal_work():
    class TenGraphDataset(TinyGraphDataset):
        def __len__(self) -> int:
            return 10

    dataset = TenGraphDataset()
    shard0 = shard_dataset_by_process(dataset, process_index=0, process_count=3)
    shard1 = shard_dataset_by_process(dataset, process_index=1, process_count=3)
    shard2 = shard_dataset_by_process(dataset, process_index=2, process_count=3)

    np.testing.assert_array_equal(shard0.indices, np.array([0, 3, 6]))
    np.testing.assert_array_equal(shard1.indices, np.array([1, 4, 7]))
    np.testing.assert_array_equal(shard2.indices, np.array([2, 5, 8]))


def test_process_info_identifies_process_zero():
    assert ProcessInfo(enabled=True, process_index=0, process_count=2).is_process_zero
    assert not ProcessInfo(enabled=True, process_index=1, process_count=2).is_process_zero


def test_distributed_runtime_config_helpers():
    assert _distributed_runtime_config({}) == {"enabled": False}
    config = {"distributed_runtime": {"enabled": True, "local_device_ids": "0,2"}}
    assert _distributed_runtime_config(config) == config["distributed_runtime"]
    assert _parse_local_device_ids("0,2") == [0, 2]
    assert _parse_local_device_ids([1, 3]) == [1, 3]
    assert _parse_local_device_ids(None) is None


def test_parallel_loader_stacks_per_device_batches():
    num_devices = min(2, jax.local_device_count())
    loader = DataLoader(
        TinyGraphDataset(),
        batch_size=1,
        shuffle=False,
        max_n_nodes=2,
        max_n_edges=2,
        avg_n_nodes=2.0,
        avg_n_edges=2.0,
    )
    batch = next(iter(ParallelLoader(loader, num_devices)))
    assert batch.n_node.shape[0] == num_devices
    assert int(jax.vmap(jraph.get_graph_padding_mask)(batch).sum()) == num_devices


def test_train_jraph_step_smoke():
    model = small_model()
    graph = make_graph(senders=[0], receivers=[1])
    padded = next(jraph.dynamically_batch(iter([graph]), n_node=4, n_edge=3, n_graph=2))
    tx, opt_state = init_jraph_optimizer(model, learning_rate=1e-4)
    try:
        model, opt_state, loss, metrics = train_jraph_step(model, opt_state, padded, tx)
    except Exception as exc:
        skip_if_kernel_unavailable(exc)
    assert jnp.isfinite(loss)
    assert jnp.isfinite(metrics["energy_mae_per_atom"])
    assert jnp.isfinite(metrics["force_mae"])


def test_pmap_train_jraph_step_smoke():
    model = small_model()
    graph = make_graph(senders=[0], receivers=[1])
    padded = next(jraph.dynamically_batch(iter([graph]), n_node=4, n_edge=3, n_graph=2))
    tx, opt_state = init_jraph_optimizer(model, learning_rate=1e-4)
    devices = jax.local_devices()
    try:
        model, ema_model, opt_state, loss, metrics = pmap_train_jraph_step(
            _replicate_for_devices(model, len(devices)),
            _replicate_for_devices(model, len(devices)),
            _replicate_for_devices(opt_state, len(devices)),
            _replicate_for_devices(padded, len(devices)),
            tx,
            jnp.asarray(0),
            1.0,
            1.0,
            0.0,
            "huber",
            0.999,
        )
    except Exception as exc:
        skip_if_kernel_unavailable(exc)
    assert jnp.all(jnp.isfinite(loss))
    assert jnp.all(jnp.isfinite(metrics["energy_mae_per_atom"]))
    assert jnp.all(jnp.isfinite(metrics["force_mae"]))
    assert len(jax.tree.leaves(model)) == len(jax.tree.leaves(ema_model))
    assert opt_state is not None


def test_pmap_train_jraph_step_forced_two_cpu_devices():
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["XLA_FLAGS"] = (
        f"{env.get('XLA_FLAGS', '')} --xla_force_host_platform_device_count=2"
    ).strip()
    script = textwrap.dedent(
        """
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path("tests").resolve()))

        import jax
        import jax.numpy as jnp
        import jraph
        import numpy as np
        from conftest import small_model
        from mace_eqx.train import init_jraph_optimizer, pmap_train_jraph_step, train_jraph_step
        from mace_eqx.train_cli import _replicate_for_devices

        if jax.local_device_count() != 2:
            raise RuntimeError(f"expected 2 CPU devices, got {jax.local_devices()}")

        positions = jnp.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], jnp.float32)
        graph = jraph.GraphsTuple(
            n_node=jnp.array([2], jnp.int32),
            n_edge=jnp.array([2], jnp.int32),
            nodes={
                "species": jnp.array([0, 1], jnp.int32),
                "positions": positions,
                "forces": jnp.zeros_like(positions),
            },
            edges={"shifts": jnp.zeros((2, 3), jnp.float32)},
            senders=jnp.array([0, 1], jnp.int32),
            receivers=jnp.array([1, 0], jnp.int32),
            globals={
                "cell": jnp.asarray(np.eye(3), jnp.float32)[None, ...],
                "energy": jnp.array([0.0], jnp.float32),
                "stress": None,
            },
        )
        padded = next(jraph.dynamically_batch(iter([graph]), n_node=4, n_edge=3, n_graph=2))
        model = small_model()
        tx, opt_state = init_jraph_optimizer(model, learning_rate=1e-4)
        _, _, single_loss, single_metrics = train_jraph_step(model, opt_state, padded, tx)

        try:
            model, ema_model, opt_state, loss, metrics = pmap_train_jraph_step(
                _replicate_for_devices(model, 2),
                _replicate_for_devices(model, 2),
                _replicate_for_devices(opt_state, 2),
                _replicate_for_devices(padded, 2),
                tx,
                jnp.asarray(0),
                1.0,
                1.0,
                0.0,
                "huber",
                0.999,
            )
        except Exception as exc:
            msg = str(exc).lower()
            kernel_markers = ("cuda", "gpu", "custom call", "uniform_1d", "indexed_linear")
            if any(m in msg for m in kernel_markers):
                print(f"SKIP_KERNEL: {exc}")
                sys.exit(77)
            raise

        assert loss.shape == (2,)
        assert metrics["energy_mae_per_atom"].shape == (2,)
        assert metrics["force_mae"].shape == (2,)
        assert jnp.all(jnp.isfinite(loss))
        assert jnp.all(jnp.isfinite(metrics["force_mae"]))
        np.testing.assert_allclose(loss, jnp.repeat(single_loss[None], 2), rtol=1e-5)
        np.testing.assert_allclose(
            metrics["energy_mae_per_atom"],
            jnp.repeat(single_metrics["energy_mae_per_atom"][None], 2),
            rtol=1e-5,
        )
        np.testing.assert_allclose(
            metrics["force_mae"],
            jnp.repeat(single_metrics["force_mae"][None], 2),
            rtol=1e-5,
        )
        print("OK forced two CPU devices")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo_root,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode == 77:
        pytest.skip(result.stdout + result.stderr)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK forced two CPU devices" in result.stdout
