"""Training helpers for flat MACE batches and padded Jraph batches.

Shape notation follows `mace.py`: `num_graphs`, `num_nodes`, and `num_edges`
refer to one padded graph batch. Multi-device training adds a leading
`num_devices` axis at the pmap call boundary.
"""

from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from jax import Array

from mace_eqx.jraph_utils import graph_targets, graphstuple_to_mace_batch
from mace_eqx.mace import MACEModel


def loss_fn(
    model: MACEModel,
    batch: dict[str, Array],
    target_E: Array,
    target_F: Array,
) -> tuple[Array, tuple[Array, Array]]:
    """Legacy flat-batch loss.

    `batch` follows the MACE flat contract: edge vectors [num_edges, 3],
    node species [num_nodes], sender/receiver indices [num_edges], node graph
    indices [num_nodes], and graph counts [num_graphs]. Targets are graph
    energies [num_graphs] and node forces [num_nodes, 3].
    """
    E, F = model(batch)  # [num_graphs], [num_nodes, 3]
    loss = jnp.mean((E - target_E) ** 2) + jnp.mean((F - target_F) ** 2)  # scalar
    return loss, (E, F)


def init_optimizer(
    model: MACEModel,
    learning_rate: float = 1e-2,
) -> tuple[optax.GradientTransformation, Any]:
    """Initialize Adam for model array leaves, preserving each parameter leaf shape."""
    tx = optax.adam(learning_rate)
    params = eqx.filter(model, eqx.is_inexact_array)  # parameter PyTree, leaf shapes unchanged
    opt_state = tx.init(params)
    return tx, opt_state


def inference(
    model: MACEModel,
    *,
    compute_forces: bool = True,
    compute_virials: bool = False,
):
    """Build a JIT inference function for one flat MACE batch.

    Outputs are energies [num_graphs], optionally forces [num_nodes, 3], and
    optionally virials [num_graphs, 3, 3].
    """
    params, static = eqx.partition(model, eqx.is_inexact_array)  # parameter/static PyTrees

    @jax.jit
    def inference_step(params: Any, batch: dict[str, Array]) -> tuple[Array, ...]:
        model = eqx.combine(params, static)
        return model(batch, compute_forces=compute_forces, compute_virials=compute_virials)

    return params, inference_step


def train_step(model: MACEModel, tx: optax.GradientTransformation):
    """Legacy flat-batch train step.

    The data shapes match `loss_fn`: graph energies [num_graphs] and node forces
    [num_nodes, 3].
    """
    params, static = eqx.partition(model, eqx.is_inexact_array)  # parameter/static PyTrees
    opt_state = tx.init(params)

    @eqx.filter_jit
    def train_step_fn(
        params: Any,
        opt_state: Any,
        batch: dict[str, Array],
        target_E: Array,
        target_F: Array,
    ) -> tuple[Any, Any, Array, tuple[Array, Array]]:
        def loss_from_params(params: Any) -> tuple[Array, tuple[Array, Array]]:
            return loss_fn(eqx.combine(params, static), batch, target_E, target_F)

        (loss, outputs), grads = eqx.filter_value_and_grad(loss_from_params, has_aux=True)(params)
        # loss: scalar; outputs: ([num_graphs], [num_nodes, 3]); grads match params.
        updates, opt_state = tx.update(grads, opt_state, params)
        params = eqx.apply_updates(params, updates)
        return params, opt_state, loss, outputs

    return params, opt_state, train_step_fn


def count_parameters(model: MACEModel) -> int:
    """Count scalar entries across all trainable parameter leaves."""
    params = eqx.filter(model, eqx.is_inexact_array)
    return sum(x.size for x in jax.tree.leaves(params) if x is not None)


def _loss_values(pred: Array, target: Array, loss_type: str) -> Array:
    """Elementwise loss; output shape matches `pred` and `target`."""
    if loss_type == "mse":
        return (pred - target) ** 2
    if loss_type == "mae":
        return jnp.abs(pred - target)
    if loss_type == "huber":
        return optax.losses.huber_loss(pred, target, delta=0.1)
    raise ValueError(f"Unknown loss_type {loss_type!r}; expected 'mse', 'mae', or 'huber'.")


def jraph_loss_fn(
    model: Any,
    graph: Any,
    energy_weight: float = 1.0,
    force_weight: float = 1.0,
    stress_weight: float = 0.0,
    loss_type: str = "huber",
) -> tuple[Array, dict[str, Array]]:
    """Loss for one padded Jraph batch.

    Shapes:
    - graph counts `n_node`/`n_edge`: [num_graphs]
    - graph senders/receivers: [num_edges]
    - graph node species/positions/forces: [num_nodes], [num_nodes, 3],
      [num_nodes, 3]
    - graph energy/cell/stress globals: [num_graphs], [num_graphs, 3, 3],
      [num_graphs, 3, 3]
    - flat MACE batch edge vectors/node graph index/edge mask: [num_edges, 3],
      [num_nodes], [num_edges]
    - predicted energy/forces/virials: [num_graphs], [num_nodes, 3],
      [num_graphs, 3, 3]

    Under pmap this function is mapped over the leading device axis, so these
    shapes are per device.
    """
    batch = graphstuple_to_mace_batch(graph)
    if stress_weight:
        (
            pred_e,  # [num_graphs]
            pred_f,  # [num_nodes, 3]
            pred_virials,  # [num_graphs, 3, 3]
        ) = model(batch, compute_virials=True)
    else:
        pred_e, pred_f = model(batch)  # [num_graphs], [num_nodes, 3]
    targets = graph_targets(graph)
    graph_mask = targets["graph_mask"]  # [num_graphs]
    node_mask = targets["node_mask"]  # [num_nodes]
    n_node = jnp.where(graph.n_node > 0, graph.n_node, 1)  # [num_graphs]

    e_values = _loss_values(
        pred_e / n_node,
        targets["energy"] / n_node,
        loss_type,
    )  # [num_graphs]
    f_values = _loss_values(pred_f, targets["forces"], loss_type)  # [num_nodes, 3]
    e_loss = jnp.sum(e_values * graph_mask) / jnp.sum(graph_mask)
    f_loss = jnp.sum(f_values * node_mask[:, None]) / (3 * jnp.sum(node_mask))
    total_loss = energy_weight * e_loss + force_weight * f_loss

    energy_errors = jnp.abs(pred_e / n_node - targets["energy"] / n_node)  # [num_graphs]
    force_errors = jnp.abs(pred_f - targets["forces"])  # [num_nodes, 3]
    metrics = {
        "energy_mae_per_atom": jnp.sum(energy_errors * graph_mask) / jnp.sum(graph_mask),
        "force_mae": jnp.sum(force_errors * node_mask[:, None]) / (3 * jnp.sum(node_mask)),
    }
    if stress_weight:
        if targets.get("stress") is None:
            raise ValueError("stress_weight > 0 requires stress targets in the dataset.")
        if graph.globals.get("cell") is None:
            raise ValueError("stress_weight > 0 requires cell data to convert virials to stress.")
        volumes = jnp.abs(jnp.linalg.det(graph.globals["cell"]))  # [num_graphs]
        volumes = jnp.where(volumes > 0.0, volumes, 1.0)  # [num_graphs]
        pred_stress = pred_virials / volumes[:, None, None]  # [num_graphs, 3, 3]
        stress_values = _loss_values(
            pred_stress,
            targets["stress"],
            loss_type,
        )  # [num_graphs, 3, 3]
        stress_loss = jnp.sum(stress_values * graph_mask[:, None, None]) / (
            9 * jnp.sum(graph_mask)
        )
        total_loss = total_loss + stress_weight * stress_loss
        stress_errors = jnp.abs(pred_stress - targets["stress"])  # [num_graphs, 3, 3]
        metrics["stress_mae"] = jnp.sum(stress_errors * graph_mask[:, None, None]) / (
            9 * jnp.sum(graph_mask)
        )
    return total_loss, metrics


def make_learning_rate_schedule(
    *,
    learning_rate: float,
    steps_per_epoch: int,
    n_epochs: int,
    warmup_epochs: int = 0,
    warmup_factor: float = 0.1,
    min_learning_rate: float = 0.0,
) -> optax.Schedule:
    """Build a scalar learning-rate schedule indexed by scalar training step."""
    steps_per_epoch = max(1, int(steps_per_epoch))
    total_steps = max(1, int(n_epochs) * steps_per_epoch)
    warmup_steps = max(0, int(warmup_epochs) * steps_per_epoch)
    if warmup_steps == 0 and min_learning_rate == learning_rate:
        return optax.constant_schedule(learning_rate)
    return optax.warmup_cosine_decay_schedule(
        init_value=learning_rate * warmup_factor,
        peak_value=learning_rate,
        end_value=min_learning_rate,
        warmup_steps=warmup_steps,
        decay_steps=total_steps,
    )


def init_jraph_optimizer(
    model: MACEModel,
    learning_rate: Any = 1e-3,
    weight_decay: float = 0.0,
    grad_clip_norm: float | None = None,
    optimizer: str = "adamw",
) -> tuple[optax.GradientTransformation, Any]:
    """Initialize optimizer state for the model parameter PyTree.

    Optimizer state mirrors trainable parameter leaves; individual leaf shapes
    are unchanged from the model.
    """
    transforms: list[optax.GradientTransformation] = []
    if grad_clip_norm is not None:
        transforms.append(optax.clip_by_global_norm(grad_clip_norm))
    if optimizer == "adam":
        transforms.append(optax.adam(learning_rate))
    elif optimizer == "adamw":
        transforms.append(optax.adamw(learning_rate=learning_rate, weight_decay=weight_decay))
    else:
        raise ValueError(f"Unknown optimizer {optimizer!r}; expected 'adam' or 'adamw'.")
    tx = optax.chain(*transforms)
    params = eqx.filter(model, eqx.is_inexact_array)  # parameter PyTree, leaf shapes unchanged
    opt_state = tx.init(params)
    return tx, opt_state


def update_ema_model(
    ema_model: MACEModel,
    model: MACEModel,
    decay: float,
    step: int | Array | None = None,
) -> MACEModel:
    """EMA update over matching model parameter leaves.

    In pmap, each leaf seen inside the mapped function has no `num_devices` axis;
    outside pmap the returned replicated model has leaves [num_devices, ...].
    """
    decay_value = decay
    if step is not None:
        decay_value = jnp.minimum(decay, (1 + step) / (10 + step))
    ema_params, ema_static = eqx.partition(ema_model, eqx.is_inexact_array)  # parameter PyTree
    model_params = eqx.filter(model, eqx.is_inexact_array)  # matching parameter PyTree
    ema_params = jax.tree.map(
        lambda ema, cur: ema * decay_value + cur * (1.0 - decay_value),
        ema_params,
        model_params,
    )
    return eqx.combine(ema_static, ema_params)


def trainable_leaves(model: MACEModel) -> tuple[tuple[Array, ...], Any, Any]:
    """Return trainable array leaves plus the structure needed to rebuild `model`."""
    params, static = eqx.partition(model, eqx.is_inexact_array)
    leaves, treedef = jax.tree.flatten(params)
    return tuple(leaves), treedef, static


def model_from_trainable_leaves(leaves: tuple[Array, ...], treedef: Any, static: Any) -> MACEModel:
    """Rebuild a model from trainable array leaves returned by `trainable_leaves`."""
    params = jax.tree.unflatten(treedef, leaves)
    return eqx.combine(params, static)


def make_pmap_train_jraph_leaves_step(treedef: Any, static: Any, tx: optax.GradientTransformation):
    """Build a distributed-safe pmap step over trainable array leaves.

    This avoids returning full Equinox/cuEquivariance static model metadata through
    distributed pmap, which can contain non-hashable descriptor internals.
    """

    def step(
        model_leaves: tuple[Array, ...],
        ema_leaves: tuple[Array, ...],
        opt_state: Any,
        graph: Any,
        step: int | Array,
        energy_weight: float,
        force_weight: float,
        stress_weight: float,
        loss_type: str,
        ema_decay: float,
    ):
        def loss_from_leaves(model_leaves: tuple[Array, ...]):
            model = model_from_trainable_leaves(model_leaves, treedef, static)
            return jraph_loss_fn(
                model, graph, energy_weight, force_weight, stress_weight, loss_type
            )

        (loss, metrics), grads = jax.value_and_grad(loss_from_leaves, has_aux=True)(model_leaves)
        grads = jax.lax.pmean(grads, axis_name="device")
        loss = jax.lax.pmean(loss, axis_name="device")
        metrics = jax.tree.map(lambda value: jax.lax.pmean(value, axis_name="device"), metrics)
        metrics["grad_norm"] = optax.global_norm(grads)
        updates, opt_state = tx.update(grads, opt_state, model_leaves)
        model_leaves = tuple(
            jax.tree.map(lambda param, update: param + update, model_leaves, updates)
        )

        decay_value = jnp.minimum(ema_decay, (1 + step) / (10 + step))
        ema_leaves = jax.tree.map(
            lambda ema, cur: ema * decay_value + cur * (1.0 - decay_value),
            ema_leaves,
            model_leaves,
        )
        return model_leaves, ema_leaves, opt_state, loss, metrics

    return jax.pmap(
        step,
        in_axes=(0, 0, 0, 0, None, None, None, None, None, None),
        axis_name="device",
    )


@eqx.filter_jit
def train_jraph_step(
    model: MACEModel,
    opt_state: Any,
    graph: Any,
    tx: optax.GradientTransformation,
    energy_weight: float = 1.0,
    force_weight: float = 1.0,
    stress_weight: float = 0.0,
    loss_type: str = "huber",
) -> tuple[MACEModel, Any, Array, dict[str, Array]]:
    """Single-device update for one padded batch.

    `graph` has graph-level leaves [num_graphs, ...], node-level leaves
    [num_nodes, ...], and edge-level leaves [num_edges, ...]. The returned loss
    and metric values are scalars.
    """
    (loss, metrics), grads = eqx.filter_value_and_grad(jraph_loss_fn, has_aux=True)(
        model,
        graph,
        energy_weight,
        force_weight,
        stress_weight,
        loss_type,
    )
    # loss: scalar; metrics: scalar leaves; grads match model parameter leaves.
    metrics["grad_norm"] = optax.global_norm(grads)  # scalar
    params = eqx.filter(model, eqx.is_inexact_array)  # parameter PyTree
    updates, opt_state = tx.update(grads, opt_state, params)  # updates match params
    return eqx.apply_updates(model, updates), opt_state, loss, metrics


@eqx.filter_pmap(
    in_axes=(0, 0, 0, 0, None, None, None, None, None, None, None),
    axis_name="device",
)
def pmap_train_jraph_step(
    model: MACEModel,
    ema_model: MACEModel,
    opt_state: Any,
    graph: Any,
    tx: optax.GradientTransformation,
    step: int | Array,
    energy_weight: float,
    force_weight: float,
    stress_weight: float,
    loss_type: str,
    ema_decay: float,
) -> tuple[MACEModel, MACEModel, Any, Array, dict[str, Array]]:
    """Multi-device update for one stacked batch.

    Inputs carry a leading device axis before pmap: graph-level leaves
    [num_devices, num_graphs, ...], node-level leaves [num_devices, num_nodes, ...],
    edge-level leaves [num_devices, num_edges, ...], and replicated model/optimizer
    array leaves [num_devices, ...]. Inside this function pmap removes
    `num_devices`, so the body sees the same [num_graphs], [num_nodes],
    [num_edges] layout as `train_jraph_step`. Returned losses/metrics are
    pmean-replicated over `num_devices`.
    """
    (loss, metrics), grads = eqx.filter_value_and_grad(jraph_loss_fn, has_aux=True)(
        model,
        graph,
        energy_weight,
        force_weight,
        stress_weight,
        loss_type,
    )
    # Inside pmap: loss is scalar, metrics are scalar leaves, grads match parameter leaves.
    # Outside pmap: returned scalar leaves have shape [num_devices].
    grads = jax.lax.pmean(grads, axis_name="device")  # averaged parameter PyTree
    loss = jax.lax.pmean(loss, axis_name="device")  # scalar per device
    metrics = jax.tree.map(lambda value: jax.lax.pmean(value, axis_name="device"), metrics)
    metrics["grad_norm"] = optax.global_norm(grads)  # scalar per device
    params = eqx.filter(model, eqx.is_inexact_array)  # parameter PyTree, no num_devices axis here
    updates, opt_state = tx.update(grads, opt_state, params)  # updates match params
    model = eqx.apply_updates(model, updates)
    ema_model = update_ema_model(ema_model, model, ema_decay, step)
    return model, ema_model, opt_state, loss, metrics


def evaluate_jraph(
    model: MACEModel,
    dataloader,
    energy_weight: float = 1.0,
    force_weight: float = 1.0,
    stress_weight: float = 0.0,
    loss_type: str = "huber",
) -> dict[str, float]:
    """Evaluate batches with the same [num_graphs], [num_nodes], [num_edges] layout."""
    totals: dict[str, float] = {}
    total_graphs = 0.0

    for graph in dataloader:
        targets = graph_targets(graph)
        graph_count = float(jnp.sum(targets["graph_mask"]))  # scalar count of real graphs
        loss, metrics = jraph_loss_fn(
            model,
            graph,
            energy_weight,
            force_weight,
            stress_weight,
            loss_type,
        )
        batch_metrics = {"loss": loss, **metrics}  # scalar values
        for name, value in batch_metrics.items():
            totals[name] = totals.get(name, 0.0) + float(value) * graph_count
        total_graphs += graph_count
    return {name: value / total_graphs for name, value in totals.items()}


def save_training_state(
    path: str | Path,
    model: Any,
    opt_state: Any,
    step: int,
    best_val_loss: float,
    *,
    ema_model: Any | None = None,
    epoch: int = 0,
    config: dict[str, Any] | None = None,
) -> None:
    """Save single-device model state.

    Multi-device callers should strip the leading [num_devices, ...] axis before
    calling this helper.
    """
    import cloudpickle

    state = {
        "model": model,
        "ema_model": ema_model,
        "opt_state": opt_state,
        "step": step,
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "config": config,
    }
    with Path(path).open("wb") as f:
        cloudpickle.dump(state, f)


def load_training_state(path: str | Path) -> dict[str, Any]:
    """Load a training state saved without a leading `num_devices` axis."""
    import cloudpickle

    with Path(path).open("rb") as f:
        state = cloudpickle.load(f)
    state.setdefault("ema_model", None)
    state.setdefault("epoch", 0)
    state.setdefault("config", None)
    return state
