import cuequivariance as cue
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mace_eqx.mace import MACEModel


def small_model(**overrides):
    defaults = dict(
        num_layers=1,
        num_features=8,
        num_species=3,
        max_ell=2,
        correlation=2,
        num_radial_basis=4,
        interaction_irreps=cue.Irreps(cue.O3, "0e+1o"),
        hidden_irreps=cue.Irreps(cue.O3, "0e"),
        offsets=np.zeros(3),
        cutoff=3.0,
        epsilon=0.1,
        skip_connection_first_layer=True,
        dtype=jnp.float32,
        key=jax.random.key(0),
    )
    defaults.update(overrides)
    return MACEModel(**defaults)  # ty: ignore[invalid-argument-type]


def random_graph_batch(num_atoms=10, num_edges=20, num_species=5, num_graphs=2):
    keys = jax.random.split(jax.random.key(42), 3)
    graph_index_np = np.arange(num_atoms, dtype=np.int32) % num_graphs
    graph_index_np.sort()
    nodes_by_graph = [np.flatnonzero(graph_index_np == i) for i in range(num_graphs)]
    rng = np.random.default_rng(42)
    edge_graphs = rng.integers(0, num_graphs, size=num_edges)
    senders = np.empty(num_edges, dtype=np.int32)
    receivers = np.empty(num_edges, dtype=np.int32)
    for edge_id, graph_id in enumerate(edge_graphs):
        nodes = nodes_by_graph[graph_id]
        senders[edge_id] = rng.choice(nodes)
        receivers[edge_id] = rng.choice(nodes)
    graph_index = jnp.asarray(graph_index_np)
    return dict(
        edge_vectors=jax.random.normal(keys[0], (num_edges, 3)),
        node_species=jax.random.randint(keys[1], (num_atoms,), 0, num_species, jnp.int32),
        senders=jnp.asarray(senders),
        receivers=jnp.asarray(receivers),
        node_graph_index=graph_index,
        graph_node_counts=jnp.zeros((num_graphs,), jnp.int32).at[graph_index].add(1),
        edge_mask=jnp.ones((num_edges,), jnp.bool_),
    )


def four_atom_graph():
    """4 atoms in 1 graph with 6 non-self edges and known positions."""
    positions = jax.random.normal(jax.random.key(10), (4, 3))
    species = jnp.array([0, 1, 2, 0], jnp.int32)
    senders = jnp.array([0, 1, 2, 3, 0, 2], jnp.int32)
    receivers = jnp.array([1, 2, 3, 0, 2, 0], jnp.int32)
    node_graph_index = jnp.zeros(4, jnp.int32)
    graph_node_counts = jnp.array([4], jnp.int32)
    edge_vectors = positions[receivers] - positions[senders]
    batch = dict(
        edge_vectors=edge_vectors,
        node_species=species,
        senders=senders,
        receivers=receivers,
        node_graph_index=node_graph_index,
        graph_node_counts=graph_node_counts,
        edge_mask=jnp.ones(6, jnp.bool_),
    )
    return positions, batch


def skip_if_kernel_unavailable(exc: Exception):
    msg = str(exc).lower()
    if any(m in msg for m in ("cuda", "gpu", "custom call", "uniform_1d", "indexed_linear")):
        pytest.skip(f"cuEquivariance kernel unavailable: {exc}")
    raise exc
