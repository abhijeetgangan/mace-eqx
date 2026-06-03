import jax
import jax.numpy as jnp
import numpy as np
from conftest import skip_if_kernel_unavailable, small_model


def test_masked_within_cutoff_edge_does_not_affect_energy():
    """A masked padded edge within cutoff must not change energy or forces.

    The NNX reference fails this (3.3% energy error) because it only masks
    forces post-gradient. Our radial_embed masking inside forward prevents
    masked edges from contributing messages.
    """
    model = small_model()
    positions = jax.random.normal(jax.random.key(10), (4, 3))
    node_species = jnp.array([0, 1, 2, 0], jnp.int32)
    senders = jnp.array([0, 1, 2, 3], jnp.int32)
    receivers = jnp.array([1, 2, 3, 0], jnp.int32)
    node_graph_index = jnp.zeros(4, jnp.int32)
    graph_node_counts = jnp.array([4], jnp.int32)
    edge_vectors = positions[receivers] - positions[senders]

    batch_real = dict(
        edge_vectors=edge_vectors,
        node_species=node_species,
        senders=senders,
        receivers=receivers,
        node_graph_index=node_graph_index,
        graph_node_counts=graph_node_counts,
        edge_mask=jnp.ones(4, jnp.bool_),
    )
    batch_padded = dict(
        edge_vectors=jnp.concatenate([edge_vectors, jnp.array([[0.5, 0.3, 0.1]])]),
        node_species=node_species,
        senders=jnp.concatenate([senders, jnp.array([0], jnp.int32)]),
        receivers=jnp.concatenate([receivers, jnp.array([2], jnp.int32)]),
        node_graph_index=node_graph_index,
        graph_node_counts=graph_node_counts,
        edge_mask=jnp.array([True, True, True, True, False]),
    )

    try:
        E_real, F_real = model(batch_real)
        E_pad, F_pad = model(batch_padded)
        _, _, V_real = model(batch_real, compute_virials=True)
        _, _, V_pad = model(batch_padded, compute_virials=True)
    except Exception as exc:
        skip_if_kernel_unavailable(exc)

    np.testing.assert_allclose(E_real, E_pad, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(F_real, F_pad, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(V_real, V_pad, atol=1e-5, rtol=1e-5)


def test_masked_zero_edge_does_not_create_nans():
    model = small_model()
    positions = jax.random.normal(jax.random.key(10), (4, 3))
    node_species = jnp.array([0, 1, 2, 0], jnp.int32)
    senders = jnp.array([0, 1, 2, 3, 0], jnp.int32)
    receivers = jnp.array([1, 2, 3, 0, 0], jnp.int32)
    edge_vectors = jnp.concatenate(
        [positions[receivers[:-1]] - positions[senders[:-1]], jnp.zeros((1, 3))]
    )
    batch = dict(
        edge_vectors=edge_vectors,
        node_species=node_species,
        senders=senders,
        receivers=receivers,
        node_graph_index=jnp.zeros(4, jnp.int32),
        graph_node_counts=jnp.array([4], jnp.int32),
        edge_mask=jnp.array([True, True, True, True, False]),
    )

    try:
        E, F = model(batch)
    except Exception as exc:
        skip_if_kernel_unavailable(exc)

    assert jnp.all(jnp.isfinite(E))
    assert jnp.all(jnp.isfinite(F))
