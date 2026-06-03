from typing import Any

import jax.numpy as jnp
import jraph
from jax import Array


def edge_vectors_from_graph(graph: Any) -> Array:
    edge_vectors = (
        graph.nodes["positions"][graph.receivers] - graph.nodes["positions"][graph.senders]
    )
    if graph.edges.get("shifts") is None or graph.globals.get("cell") is None:
        return edge_vectors

    edge_graphs = jnp.repeat(
        jnp.arange(graph.n_edge.shape[0], dtype=jnp.int32),
        graph.n_edge.astype(jnp.int32),
        total_repeat_length=graph.senders.shape[0],
    )
    shift_vectors = jnp.einsum(
        "ei,eij->ej",
        graph.edges["shifts"],
        graph.globals["cell"][edge_graphs],
    )
    return edge_vectors + shift_vectors


def graphstuple_to_mace_batch(graph: Any) -> dict[str, Array]:
    graph_mask: Any = jraph.get_graph_padding_mask(graph)
    edge_mask: Any = jraph.get_edge_padding_mask(graph)
    edge_mask = jnp.where(jnp.any(graph_mask), edge_mask, jnp.ones_like(edge_mask))
    node_graph_index = jnp.repeat(
        jnp.arange(graph.n_node.shape[0], dtype=jnp.int32),
        graph.n_node.astype(jnp.int32),
        total_repeat_length=graph.nodes["species"].shape[0],
    )
    return {
        "edge_vectors": edge_vectors_from_graph(graph),
        "node_species": graph.nodes["species"].astype(jnp.int32),
        "senders": graph.senders.astype(jnp.int32),
        "receivers": graph.receivers.astype(jnp.int32),
        "node_graph_index": node_graph_index,
        "graph_node_counts": graph.n_node.astype(jnp.int32),
        "edge_mask": edge_mask,
    }


def graph_targets(graph: Any) -> dict[str, Any]:
    energy = graph.globals["energy"]
    if energy.ndim > 1 and energy.shape[-1] == 1:
        energy = jnp.squeeze(energy, axis=-1)
    graph_mask: Any = jraph.get_graph_padding_mask(graph)
    is_padded_batch = jnp.any(graph_mask)
    graph_mask = jnp.where(is_padded_batch, graph_mask, jnp.ones_like(graph_mask))
    node_mask: Any = jraph.get_node_padding_mask(graph)
    edge_mask: Any = jraph.get_edge_padding_mask(graph)
    targets = {
        "energy": energy,
        "forces": graph.nodes["forces"],
        "node_mask": jnp.where(is_padded_batch, node_mask, jnp.ones_like(node_mask)),
        "edge_mask": jnp.where(is_padded_batch, edge_mask, jnp.ones_like(edge_mask)),
        "graph_mask": graph_mask,
    }
    if graph.globals.get("stress") is not None:
        targets["stress"] = graph.globals["stress"]
    return targets
