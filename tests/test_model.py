import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from conftest import random_graph_batch, skip_if_kernel_unavailable, small_model

from mace_eqx.train import (
    count_parameters,
    inference,
    init_optimizer,
    loss_fn,
    train_step,
)


def test_forward_shapes_and_finiteness():
    model = small_model()
    batch = random_graph_batch(num_species=3)
    try:
        E, F = model(batch)
    except Exception as exc:
        skip_if_kernel_unavailable(exc)
    assert E.shape == (2,)
    assert F.shape == (10, 3)
    assert jnp.all(jnp.isfinite(E)) and jnp.all(jnp.isfinite(F))


def test_jit_matches_eager():
    model = small_model()
    batch = random_graph_batch(num_species=3)
    try:
        E, F = model(batch)
        params, inference_step = inference(model)
        E_jit, F_jit = inference_step(params, batch)
    except Exception as exc:
        skip_if_kernel_unavailable(exc)
    np.testing.assert_allclose(E, E_jit, atol=1e-5)
    np.testing.assert_allclose(F, F_jit, atol=1e-5)


def test_node_energies_aggregate_to_graph_energies():
    model = small_model()
    batch = random_graph_batch(num_species=3)
    try:
        E, _ = model(batch)
        species_sort_perm = jnp.argsort(batch["node_species"])
        sorted_node_species = batch["node_species"][species_sort_perm]
        sorted_node_graph_index = batch["node_graph_index"][species_sort_perm]
        inverse_species_sort_perm = (
            jnp.zeros_like(species_sort_perm)
            .at[species_sort_perm]
            .set(jnp.arange(species_sort_perm.shape[0]))
        )
        species_sorted_senders = inverse_species_sort_perm[batch["senders"]]
        species_sorted_receivers = inverse_species_sort_perm[batch["receivers"]]
        species_counts = jnp.zeros((model.num_species,), jnp.int32).at[sorted_node_species].add(1)
        atom_energies = model.node_energies(
            batch["edge_vectors"],
            sorted_node_species,
            species_sorted_senders,
            species_sorted_receivers,
            species_counts,
            batch["edge_mask"],
        )
    except Exception as exc:
        skip_if_kernel_unavailable(exc)

    E_from_nodes = (
        jnp.zeros(batch["graph_node_counts"].shape[0], atom_energies.dtype)
        .at[sorted_node_graph_index]
        .add(atom_energies)
    )
    assert atom_energies.shape == sorted_node_species.shape
    assert jnp.all(jnp.isfinite(atom_energies))
    np.testing.assert_allclose(E, E_from_nodes, atol=1e-5)


def test_call_can_skip_force_computation():
    model = small_model()
    batch = random_graph_batch(num_species=3)
    try:
        E, _ = model(batch)
        (E_only,) = model(batch, compute_forces=False)
        params, inference_step = inference(model, compute_forces=False)
        (E_jit,) = inference_step(params, batch)
    except Exception as exc:
        skip_if_kernel_unavailable(exc)

    np.testing.assert_allclose(E, E_only, atol=1e-5)
    np.testing.assert_allclose(E, E_jit, atol=1e-5)


def test_call_can_compute_virials():
    model = small_model()
    batch = random_graph_batch(num_species=3)
    try:
        E, F, V = model(batch, compute_virials=True)
        params, inference_step = inference(model, compute_virials=True)
        E_jit, F_jit, V_jit = inference_step(params, batch)
    except Exception as exc:
        skip_if_kernel_unavailable(exc)

    assert E.shape == (2,)
    assert F.shape == (10, 3)
    assert V.shape == (2, 3, 3)
    assert jnp.all(jnp.isfinite(V))
    np.testing.assert_allclose(E, E_jit, atol=1e-5)
    np.testing.assert_allclose(F, F_jit, atol=1e-5)
    np.testing.assert_allclose(V, V_jit, atol=1e-5)


def test_virial_sign_matches_symmetric_strain_gradient():
    model = small_model()
    batch = random_graph_batch(num_atoms=4, num_edges=8, num_species=3, num_graphs=1)
    strain_direction = jnp.array(
        [[0.2, -0.1, 0.05], [-0.1, 0.3, 0.07], [0.05, 0.07, -0.15]],
        dtype=batch["edge_vectors"].dtype,
    )
    eps = 1e-3

    def energy_at_strain(scale):
        strained_edges = batch["edge_vectors"] + scale * batch["edge_vectors"] @ strain_direction
        strained_batch = {**batch, "edge_vectors": strained_edges}
        (E,) = model(strained_batch, compute_forces=False)
        return jnp.sum(E)

    try:
        _, _, V = model(batch, compute_virials=True)
        finite_diff = (energy_at_strain(eps) - energy_at_strain(-eps)) / (2 * eps)
    except Exception as exc:
        skip_if_kernel_unavailable(exc)

    virial_directional = jnp.sum(V[0] * strain_direction)
    np.testing.assert_allclose(virial_directional, -finite_diff, atol=2e-2, rtol=2e-2)


def test_train_step_runs():
    model = small_model()
    batch = random_graph_batch(num_species=3)
    try:
        E, F = model(batch)
        tx, opt_state = init_optimizer(model)
        params, opt_state, train_step_fn = train_step(model, tx)
        params, opt_state, loss, _ = train_step_fn(
            params, opt_state, batch, jnp.zeros_like(E), jnp.zeros_like(F)
        )
        jax.block_until_ready(loss)
    except Exception as exc:
        skip_if_kernel_unavailable(exc)
    assert count_parameters(model) > 0


def test_partitioned_inference_matches_filter_jit():
    model = small_model()
    batch = random_graph_batch(num_species=3)
    try:
        E, F = model(batch)
        params, inference_step = inference(model)
        E_partitioned, F_partitioned = inference_step(params, batch)
    except Exception as exc:
        skip_if_kernel_unavailable(exc)

    np.testing.assert_allclose(E, E_partitioned, atol=1e-5)
    np.testing.assert_allclose(F, F_partitioned, atol=1e-5)


def test_partitioned_train_step_matches_eager_loss_and_outputs():
    model = small_model()
    batch = random_graph_batch(num_species=3)
    try:
        E, F = model(batch)
        target_E = jnp.zeros_like(E)
        target_F = jnp.zeros_like(F)
        tx, opt_state = init_optimizer(model)
        loss, outputs = loss_fn(model, batch, target_E, target_F)
        params, partitioned_opt_state, train_step_fn = train_step(model, tx)
        _, _, partitioned_loss, partitioned_outputs = train_step_fn(
            params, partitioned_opt_state, batch, target_E, target_F
        )
    except Exception as exc:
        skip_if_kernel_unavailable(exc)

    np.testing.assert_allclose(loss, partitioned_loss, atol=1e-5)
    np.testing.assert_allclose(outputs[0], partitioned_outputs[0], atol=1e-5)
    np.testing.assert_allclose(outputs[1], partitioned_outputs[1], atol=1e-5)


def test_static_metadata_excluded_from_params():
    model = small_model()
    params = eqx.filter(model, eqx.is_inexact_array)
    leaves = [x for x in jax.tree.leaves(params) if x is not None]
    assert model.offsets == (0.0, 0.0, 0.0)
    assert count_parameters(model) == sum(x.size for x in leaves)


def test_static_constants_support_model_dtypes():
    for dtype in (jnp.float32, jnp.float16, jnp.bfloat16):
        model = small_model(dtype=dtype)
        sc = model.layers[0].sc
        projection = jnp.asarray(sc.projection, dtype=sc.w.dtype)
        assert sc.w.dtype == dtype
        assert projection.dtype == dtype
