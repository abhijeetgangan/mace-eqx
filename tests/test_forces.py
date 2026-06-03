import jax.numpy as jnp
import numpy as np
from conftest import four_atom_graph, skip_if_kernel_unavailable, small_model


def test_forces_equal_negative_position_gradient():
    """F = -dE/d(positions) when edge_vectors = positions[receivers] - positions[senders]."""
    model = small_model()
    positions, batch = four_atom_graph()
    senders, receivers = batch["senders"], batch["receivers"]

    try:
        _, F_model = model(batch)
    except Exception as exc:
        skip_if_kernel_unavailable(exc)

    eps = 1e-4
    F_fd = np.zeros((4, 3))
    for i in range(4):
        for j in range(3):
            pos_p = positions.at[i, j].add(eps)
            pos_m = positions.at[i, j].add(-eps)
            bp = {**batch, "edge_vectors": pos_p[receivers] - pos_p[senders]}
            bm = {**batch, "edge_vectors": pos_m[receivers] - pos_m[senders]}
            try:
                E_p, _ = model(bp)
                E_m, _ = model(bm)
            except Exception as exc:
                skip_if_kernel_unavailable(exc)
            F_fd[i, j] = -(float(jnp.sum(E_p)) - float(jnp.sum(E_m))) / (2 * eps)

    np.testing.assert_allclose(F_model, F_fd, atol=1e-2, rtol=1e-2)
