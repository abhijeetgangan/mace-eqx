import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jraph
import numpy as np
import yaml

from mace_eqx.config import MACEConfig
from mace_eqx.data import (
    AseDBDataset,
    ConcatDataset,
    DataLoader,
    ExtXYZDataset,
    ParallelLoader,
    average_atom_energies,
    dataset_stats,
    prefetch,
    shard_dataset_by_process,
)
from mace_eqx.mace import MACEModel
from mace_eqx.serialization import save_model
from mace_eqx.train import (
    count_parameters,
    evaluate_jraph,
    init_jraph_optimizer,
    load_training_state,
    make_learning_rate_schedule,
    make_pmap_train_jraph_leaves_step,
    model_from_trainable_leaves,
    pmap_train_jraph_step,
    save_training_state,
    train_jraph_step,
    trainable_leaves,
    update_ema_model,
)


@dataclass(frozen=True)
class ProcessInfo:
    enabled: bool = False
    process_index: int = 0
    process_count: int = 1

    @property
    def is_process_zero(self) -> bool:
        return self.process_index == 0


def _make_dataset(paths: str | list[str], config: dict[str, Any]):
    atomic_numbers = [int(n) for n in config["atomic_numbers"]]
    cutoff = float(config.get("cutoff", 5.0))

    def build(path: str):
        suffixes = {suffix.lower() for suffix in Path(path).suffixes}
        if suffixes & {".xyz", ".extxyz"}:
            return ExtXYZDataset(path, atomic_numbers=atomic_numbers, cutoff=cutoff)
        return AseDBDataset(path, atomic_numbers=atomic_numbers, cutoff=cutoff)

    datasets = [build(path) for path in paths] if isinstance(paths, list) else [build(paths)]
    return datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)


def _atom_energies(config: dict[str, Any], train_dataset) -> list[float]:
    atomic_numbers = [int(n) for n in config["atomic_numbers"]]
    if "atom_energies" not in config:
        return average_atom_energies(train_dataset)
    values = config["atom_energies"]
    return [float(values.get(n, values.get(str(n)))) for n in atomic_numbers]


def _tree_first_device(tree: Any) -> Any:
    """Drop the leading device axis from replicated array leaves [num_devices, ...]."""
    return jax.tree.map(lambda x: x[0] if hasattr(x, "shape") and x.shape else x, tree)


def _replicate_for_devices(tree: Any, num_devices: int) -> Any:
    """Add a leading device axis [num_devices, ...] to every array leaf."""
    arrays, static = eqx.partition(tree, eqx.is_array)
    arrays = jax.tree.map(lambda x: jnp.stack([x] * num_devices), arrays)
    return eqx.combine(static, arrays)


def _write_jsonl(path: Path, record: dict[str, Any]) -> None:
    def encode(value: Any):
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, (np.generic, jax.Array)):
            return np.asarray(value).item()
        raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(record, default=encode, sort_keys=True) + "\n")


def _parse_local_device_ids(value: Any) -> list[int] | None:
    if value is None or value == "":
        return None
    if isinstance(value, str):
        return [int(part) for part in value.split(",") if part]
    return [int(device_id) for device_id in value]


def _env_int(name: str) -> int | None:
    value = os.environ.get(name)
    return int(value) if value not in (None, "") else None


def _distributed_runtime_config(config: dict[str, Any]) -> dict[str, Any]:
    runtime = dict(config.get("distributed_runtime", {}))
    if not runtime:
        return {"enabled": False}
    return runtime


def _initialize_distributed_runtime(config: dict[str, Any]) -> ProcessInfo:
    runtime = _distributed_runtime_config(config)
    if not bool(runtime.get("enabled", False)):
        return ProcessInfo()

    timeout = int(runtime.get("initialization_timeout", 300))
    if bool(runtime.get("auto_slurm", False)) and not runtime.get("coordinator_address"):
        jax.distributed.initialize(initialization_timeout=timeout)
    else:
        coordinator_address = runtime.get("coordinator_address") or os.environ.get(
            "JAX_COORDINATOR_ADDRESS"
        )
        num_processes = runtime.get("num_processes") or _env_int("JAX_NUM_PROCESSES")
        process_id = runtime.get("process_id") or _env_int("JAX_PROCESS_ID")
        if num_processes is None:
            num_processes = _env_int("SLURM_NTASKS")
        if process_id is None:
            process_id = _env_int("SLURM_PROCID")
        local_device_ids = _parse_local_device_ids(
            runtime.get("local_device_ids", os.environ.get("JAX_LOCAL_DEVICE_IDS"))
        )
        if coordinator_address is None or num_processes is None or process_id is None:
            raise ValueError(
                "distributed_runtime.enabled requires coordinator_address, num_processes, "
                "and process_id via config or JAX_* environment variables."
            )
        jax.distributed.initialize(
            coordinator_address=str(coordinator_address),
            num_processes=int(num_processes),
            process_id=int(process_id),
            local_device_ids=local_device_ids,
            initialization_timeout=timeout,
        )

    return ProcessInfo(
        enabled=True,
        process_index=jax.process_index(),
        process_count=jax.process_count(),
    )


def _make_loader(
    dataset,
    config: dict[str, Any],
    stats: dict[str, Any],
    *,
    shuffle: bool,
    seed: int = 0,
) -> DataLoader:
    """Create batches with graph, node, and edge leaves matching `mace.py` notation."""
    return DataLoader(
        dataset,
        batch_size=int(config.get("batch_size", 1)),
        shuffle=shuffle,
        seed=seed,
        max_n_nodes=int(stats["max_n_nodes"]),
        max_n_edges=int(stats["max_n_edges"]),
        avg_n_nodes=float(stats["avg_n_nodes"]),
        avg_n_edges=float(stats["avg_n_edges"]),
        num_workers=int(config.get("num_workers", 0)),
        prefetch_factor=int(config.get("prefetch_factor", 2)),
    )


def make_schedule(
    config: dict[str, Any],
    *,
    steps_per_epoch: int,
    n_epochs: int,
):
    learning_rate = float(config.get("learning_rate", 1e-3))
    schedule_name = str(config.get("lr_schedule", config.get("schedule", "constant")))
    if schedule_name == "constant":
        return lambda _: learning_rate
    if schedule_name == "cosine":
        return make_learning_rate_schedule(
            learning_rate=learning_rate,
            steps_per_epoch=steps_per_epoch,
            n_epochs=n_epochs,
            warmup_epochs=int(config.get("warmup_epochs", 0)),
            warmup_factor=float(config.get("warmup_factor", 0.1)),
            min_learning_rate=float(config.get("min_learning_rate", 0.0)),
        )
    raise ValueError(f"Unknown lr_schedule {schedule_name!r}; expected 'constant' or 'cosine'.")


def train(config_path: str | Path) -> None:
    config = yaml.safe_load(Path(config_path).read_text())
    process_info = _initialize_distributed_runtime(config)
    seed = int(config.get("seed", 0))
    train_dataset = _make_dataset(config["train_path"], config)
    if "valid_frac" in config:
        train_dataset, valid_dataset = train_dataset.split(float(config["valid_frac"]), seed=seed)
    else:
        valid_dataset = _make_dataset(config["valid_path"], config)
    extra_valid_path = config.get("extra_valid_path", config.get("extra_val_path"))
    extra_valid_dataset = _make_dataset(extra_valid_path, config) if extra_valid_path else None

    atom_energies = _atom_energies(config, train_dataset)
    stats_keys = {
        "shift",
        "scale",
        "avg_n_neighbors",
        "max_n_edges",
        "max_n_nodes",
        "avg_n_nodes",
        "avg_n_edges",
    }
    stats = (
        {key: config[key] for key in stats_keys}
        if stats_keys.issubset(config)
        else dataset_stats(train_dataset, atom_energies)
    )
    if process_info.process_count > 1:
        train_dataset = shard_dataset_by_process(
            train_dataset,
            process_index=process_info.process_index,
            process_count=process_info.process_count,
        )
    model_kwargs = dict(config.get("model", {}))
    model_config = MACEConfig(
        num_species=len(config["atomic_numbers"]),
        offsets=tuple(atom_energies),
        cutoff=float(config.get("cutoff", model_kwargs.pop("cutoff", 5.0))),
        **model_kwargs,
    )

    key = jax.random.key(seed)
    model = MACEModel(key=key, **model_config.to_model_kwargs())
    ema_model = jax.tree.map(lambda x: x.copy() if hasattr(x, "copy") else x, model)
    n_epochs = int(config.get("n_epochs", 1))
    distributed_config = config.get("distributed", "auto")
    if process_info.process_count > 1:
        distributed = True
    elif distributed_config == "auto":
        distributed = jax.local_device_count() > 1
    elif isinstance(distributed_config, str):
        distributed = distributed_config.lower() in {"1", "true", "yes", "on"}
    else:
        distributed = bool(distributed_config)
    num_devices = jax.local_device_count() if distributed else 1
    global_batch_size = int(config.get("batch_size", 1)) * num_devices
    steps_per_epoch = max(1, len(train_dataset) // global_batch_size)
    schedule = make_schedule(config, steps_per_epoch=steps_per_epoch, n_epochs=n_epochs)
    tx, opt_state = init_jraph_optimizer(
        model,
        learning_rate=schedule,
        weight_decay=float(config.get("weight_decay", 0.0)),
        grad_clip_norm=config.get("grad_clip_norm"),
        optimizer=str(config.get("optimizer", "adamw")),
    )
    leaf_distributed = process_info.process_count > 1

    step = 0
    start_epoch = 0
    best_val_loss = float("inf")
    if config.get("resume_from"):
        state = load_training_state(config["resume_from"])
        model = state["model"]
        ema_model = state["ema_model"] if state["ema_model"] is not None else model
        step = int(state["step"])
        start_epoch = int(state["epoch"])
        best_val_loss = float(state["best_val_loss"])
        opt_state = state["opt_state"]

    train_loader = _make_loader(train_dataset, config, stats, shuffle=True, seed=seed)
    valid_loader = (
        _make_loader(valid_dataset, config, stats, shuffle=False, seed=seed)
        if process_info.is_process_zero
        else None
    )
    extra_valid_loader = (
        _make_loader(extra_valid_dataset, config, stats, shuffle=False, seed=seed)
        if extra_valid_dataset is not None and process_info.is_process_zero
        else None
    )
    train_iterable = ParallelLoader(train_loader, num_devices) if distributed else train_loader

    checkpoint_path = Path(config.get("checkpoint_path", "runs/mace_eqx_jraph.eqx"))
    state_path = Path(config.get("state_path", str(checkpoint_path) + ".state.pkl"))
    metrics_path = Path(config.get("metrics_path", checkpoint_path.with_suffix(".metrics.jsonl")))
    snapshot_dir = Path(config.get("snapshot_dir", checkpoint_path.parent / "snapshots"))
    if process_info.is_process_zero:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)

    if leaf_distributed:
        model_leaves, model_treedef, model_static = trainable_leaves(model)
        ema_leaves, _, _ = trainable_leaves(ema_model)
        opt_state = tx.init(model_leaves)
        model_leaves = _replicate_for_devices(model_leaves, num_devices)
        ema_leaves = _replicate_for_devices(ema_leaves, num_devices)
        opt_state = _replicate_for_devices(opt_state, num_devices)
        pmap_leaves_step = make_pmap_train_jraph_leaves_step(model_treedef, model_static, tx)
    elif distributed:
        model = _replicate_for_devices(model, num_devices)
        ema_model = _replicate_for_devices(ema_model, num_devices)
        opt_state = _replicate_for_devices(opt_state, num_devices)

    model_for_count = (
        model_from_trainable_leaves(model_leaves, model_treedef, model_static)
        if leaf_distributed
        else (_tree_first_device(model) if distributed else model)
    )
    param_count = count_parameters(model_for_count)
    if process_info.is_process_zero:
        print(
            f"Training on {len(train_dataset)} local graphs per process; "
            f"params={param_count:,}; devices={num_devices}; "
            f"processes={process_info.process_count}; distributed={distributed}"
        )
        _write_jsonl(
            metrics_path,
            {
                "event": "start",
                "time": time.time(),
                "local_train_graphs": len(train_dataset),
                "valid_graphs": len(valid_dataset),
                "devices": num_devices,
                "process_index": process_info.process_index,
                "processes": process_info.process_count,
                "effective_global_batch_size": int(config.get("batch_size", 1))
                * num_devices
                * process_info.process_count,
                "distributed": distributed,
                "params": param_count,
            },
        )

    energy_weight = float(config.get("energy_weight", 1.0))
    force_weight = float(config.get("force_weight", 1.0))
    stress_weight = float(config.get("stress_weight", 0.0))
    loss_type = str(config.get("loss_type", "huber"))
    ema_decay = float(config.get("ema_decay", 0.999))
    log_every = int(config.get("log_every", 10))
    save_every = int(config.get("save_every", 0))

    for epoch in range(start_epoch, n_epochs):
        epoch_start = time.time()
        train_loader.set_epoch(epoch)
        for graph in prefetch(train_iterable, queue_size=int(config.get("queue_size", 4))):
            batch_start = time.time()
            if leaf_distributed:
                model_leaves, ema_leaves, opt_state, loss, metrics = pmap_leaves_step(
                    model_leaves,
                    ema_leaves,
                    opt_state,
                    graph,
                    jnp.asarray(step),
                    energy_weight,
                    force_weight,
                    stress_weight,
                    loss_type,
                    ema_decay,
                )
            elif distributed:
                model, ema_model, opt_state, loss, metrics = pmap_train_jraph_step(
                    model,
                    ema_model,
                    opt_state,
                    graph,
                    tx,
                    jnp.asarray(step),
                    energy_weight,
                    force_weight,
                    stress_weight,
                    loss_type,
                    ema_decay,
                )
            else:
                model, opt_state, loss, metrics = train_jraph_step(
                    model,
                    opt_state,
                    graph,
                    tx,
                    energy_weight,
                    force_weight,
                    stress_weight,
                    loss_type,
                )
                ema_model = update_ema_model(ema_model, model, ema_decay, jnp.asarray(step))
            step += 1
            if process_info.is_process_zero and step % log_every == 0:
                graph_mask = (
                    jax.vmap(jraph.get_graph_padding_mask)(graph)
                    if distributed
                    else jraph.get_graph_padding_mask(graph)
                )
                graph_count = float(np.asarray(graph_mask).sum())
                record = {
                    "event": "train",
                    "time": time.time(),
                    "epoch": epoch + 1,
                    "step": step,
                    "loss": float(np.asarray(loss).mean()),
                    "learning_rate": float(np.asarray(schedule(step))),
                    "batch_graphs": graph_count,
                    "step_time": time.time() - batch_start,
                }
                for name, value in metrics.items():
                    record[name] = float(np.asarray(value).mean())
                _write_jsonl(metrics_path, record)
                print(
                    f"step={step} loss={record['loss']:.6g} "
                    f"energy_mae_per_atom={record['energy_mae_per_atom']:.6g} "
                    f"force_mae={record['force_mae']:.6g} lr={record['learning_rate']:.3g}"
                )

        if process_info.is_process_zero:
            assert valid_loader is not None
            if leaf_distributed:
                ema_local_leaves = jax.tree.map(lambda x: x[0], ema_leaves)
                eval_model = model_from_trainable_leaves(
                    ema_local_leaves,
                    model_treedef,
                    model_static,
                )
            else:
                eval_model = _tree_first_device(ema_model) if distributed else ema_model
            val_metrics = evaluate_jraph(
                eval_model,
                valid_loader,
                energy_weight,
                force_weight,
                stress_weight,
                loss_type,
            )
            val_record = {
                "event": "val",
                "time": time.time(),
                "epoch": epoch + 1,
                "step": step,
                "epoch_time": time.time() - epoch_start,
                **{name: float(value) for name, value in val_metrics.items()},
            }
            _write_jsonl(metrics_path, val_record)
            print(f"epoch={epoch + 1} val={val_metrics}")
            if extra_valid_loader is not None:
                extra_metrics = evaluate_jraph(
                    eval_model,
                    extra_valid_loader,
                    energy_weight,
                    force_weight,
                    stress_weight,
                    loss_type,
                )
                _write_jsonl(
                    metrics_path,
                    {
                        "event": "extra_val",
                        "time": time.time(),
                        "epoch": epoch + 1,
                        "step": step,
                        **{name: float(value) for name, value in extra_metrics.items()},
                    },
                )
                print(f"epoch={epoch + 1} extra_val={extra_metrics}")

            if val_metrics["loss"] < best_val_loss:
                best_val_loss = val_metrics["loss"]
                save_model(checkpoint_path, eval_model, model_config)
                _write_jsonl(
                    metrics_path,
                    {
                        "event": "checkpoint",
                        "time": time.time(),
                        "epoch": epoch + 1,
                        "step": step,
                        "path": checkpoint_path,
                        "best_val_loss": best_val_loss,
                    },
                )

            if leaf_distributed:
                model_state = model_from_trainable_leaves(
                    jax.tree.map(lambda x: x[0], model_leaves),
                    model_treedef,
                    model_static,
                )
                ema_state = model_from_trainable_leaves(
                    jax.tree.map(lambda x: x[0], ema_leaves),
                    model_treedef,
                    model_static,
                )
            else:
                model_state = _tree_first_device(model) if distributed else model
                ema_state = _tree_first_device(ema_model) if distributed else ema_model
            opt_state_to_save = _tree_first_device(opt_state) if distributed else opt_state
            save_training_state(
                state_path,
                model_state,
                opt_state_to_save,
                step,
                best_val_loss,
                ema_model=ema_state,
                epoch=epoch + 1,
                config=config,
            )
            if save_every and (epoch + 1) % save_every == 0:
                snapshot_dir.mkdir(parents=True, exist_ok=True)
                save_training_state(
                    snapshot_dir / f"epoch_{epoch + 1:04d}.state.pkl",
                    model_state,
                    opt_state_to_save,
                    step,
                    best_val_loss,
                    ema_model=ema_state,
                    epoch=epoch + 1,
                    config=config,
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MACE-EQX with Jraph dynamic batching.")
    parser.add_argument("config", type=str)
    args = parser.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()
