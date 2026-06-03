import argparse
import time

import jax
import jax.numpy as jnp

from mace_eqx.config import preset_config
from mace_eqx.mace import MACEModel
from mace_eqx.train import (
    count_parameters,
    inference,
    init_optimizer,
    train_step,
)


def time_repeated(
    first_call, repeated_call, block_until_ready, iterations: int
) -> tuple[float, float]:
    t0 = time.perf_counter()
    out = first_call()
    jax.block_until_ready(block_until_ready(out))
    compile_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(iterations):
        out = repeated_call(out)
    jax.block_until_ready(block_until_ready(out))
    runtime_ms = 1e3 * (time.perf_counter() - t0) / iterations
    return compile_time, runtime_ms


def benchmark(
    model_size: str,
    num_atoms: int,
    num_edges: int,
    dtype: jnp.dtype,
    iterations: int = 10,
):
    assert model_size in ["MP-S", "MP-M", "MP-L", "OFF-S", "OFF-M", "OFF-L"]
    dtype = jnp.dtype(dtype)

    num_species = 50
    num_graphs = 100
    config = preset_config(model_size, num_species=num_species, dtype=dtype.name)

    edge_vectors = jax.random.normal(jax.random.key(0), (num_edges, 3), dtype)
    node_species = jax.random.randint(jax.random.key(0), (num_atoms,), 0, num_species, jnp.int32)
    senders, receivers = jax.random.randint(
        jax.random.key(0), (2, num_edges), 0, num_atoms, jnp.int32
    )
    node_graph_index = jax.random.randint(
        jax.random.key(0), (num_atoms,), 0, num_graphs, jnp.int32
    )
    node_graph_index = jnp.sort(node_graph_index)
    target_E = jax.random.normal(jax.random.key(0), (num_graphs,), dtype)
    target_F = jax.random.normal(jax.random.key(0), (num_atoms, 3), dtype)
    graph_node_counts = jnp.zeros((num_graphs,), dtype=jnp.int32).at[node_graph_index].add(1)
    edge_mask = jnp.ones((num_edges,), dtype=jnp.bool_)

    batch_dict = dict(
        edge_vectors=edge_vectors,
        node_species=node_species,
        senders=senders,
        receivers=receivers,
        node_graph_index=node_graph_index,
        graph_node_counts=graph_node_counts,
        edge_mask=edge_mask,
    )

    def make_model() -> MACEModel:
        return MACEModel(key=jax.random.key(0), **config.to_model_kwargs())

    print(
        f"MACE-EQX {model_size}: {num_atoms} atoms, {num_edges} edges, "
        f"{dtype}, {count_parameters(make_model()):,} params",
        flush=True,
    )

    model = make_model()
    tx, _ = init_optimizer(model, 1e-2)
    params, opt_state, train_step_fn = train_step(model, tx)
    infer_params, inference_step = inference(model)

    def run_train(prev):
        params, opt_state = prev[:2] if isinstance(prev, tuple) and len(prev) == 4 else prev
        return train_step_fn(params, opt_state, batch_dict, target_E, target_F)

    train_times = time_repeated(
        lambda: train_step_fn(params, opt_state, batch_dict, target_E, target_F),
        run_train,
        lambda out: out[2],
        iterations,
    )
    params, opt_state, _, _ = train_step_fn(params, opt_state, batch_dict, target_E, target_F)
    infer_params = params

    infer_times = time_repeated(
        lambda: inference_step(infer_params, batch_dict),
        lambda _out: inference_step(infer_params, batch_dict),
        lambda out: out,
        iterations,
    )

    print(
        f"train {train_times[1]:.1f}ms, inference {infer_times[1]:.1f}ms, "
        f"compile {train_times[0]:.1f}s + {infer_times[0]:.1f}s",
        flush=True,
    )


def main():
    jax.config.update("jax_enable_x64", True)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dtype",
        nargs="+",
        choices=["float32", "float64", "float16", "bfloat16"],
        default=["float32"],
    )
    parser.add_argument(
        "--model",
        nargs="+",
        choices=["MP-S", "MP-M", "MP-L", "OFF-S", "OFF-M", "OFF-L"],
        default=["MP-S"],
    )
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--nodes", type=int)
    parser.add_argument("--edges", type=int)
    parser.add_argument(
        "--larger",
        action="store_true",
        help="Use larger benchmark sizes (4x atoms and edges)",
    )
    args = parser.parse_args()

    defaults = {"MP": (3_000, 160_000), "OFF": (4_000, 70_000)}
    defaults_larger = {"MP": (12_000, 640_000), "OFF": (16_000, 280_000)}

    for dtype_str in args.dtype:
        for model_size in args.model:
            prefix = model_size.split("-")[0]
            size_defaults = defaults_larger if args.larger else defaults
            num_atoms = args.nodes or size_defaults[prefix][0]
            num_edges = args.edges or size_defaults[prefix][1]
            benchmark(
                model_size,
                num_atoms,
                num_edges,
                getattr(jnp, dtype_str),
                args.iterations,
            )


if __name__ == "__main__":
    main()
