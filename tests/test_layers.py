import cuequivariance as cue
import jax
import jax.numpy as jnp
from conftest import skip_if_kernel_unavailable

from mace_eqx.eqx_layers import MLP, IrrepsIndexedLinear, IrrepsLinear, SphericalHarmonics
from mace_eqx.mace import MessagePassing, SymmetricContraction


def test_mlp_shape():
    y = MLP([4, 8, 3], jax.nn.silu, key=jax.random.key(0))(jnp.ones((5, 4)))
    assert y.shape == (5, 3)


def test_irreps_linear_shape():
    irreps = cue.Irreps(cue.O3, "2x0e + 3x1o")
    x = {cue.O3(0, 1): jnp.ones((4, 2, 1)), cue.O3(1, -1): jnp.ones((4, 3, 3))}
    y = IrrepsLinear(irreps, irreps, key=jax.random.key(0))(x)  # ty: ignore[invalid-argument-type]
    assert y[cue.O3(0, 1)].shape == (4, 2, 1)
    assert y[cue.O3(1, -1)].shape == (4, 3, 3)


def test_spherical_harmonics_shape():
    y = SphericalHarmonics(2)(jnp.ones((5, 3)))
    assert y[cue.O3(0, 1)].shape == (5, 1, 1)
    assert y[cue.O3(1, -1)].shape == (5, 1, 3)
    assert y[cue.O3(2, 1)].shape == (5, 1, 5)


def test_indexed_linear_shape():
    irreps_in = cue.Irreps(cue.O3, "2x0e")
    irreps_out = cue.Irreps(cue.O3, "3x0e")
    layer = IrrepsIndexedLinear(irreps_in, irreps_out, 2, key=jax.random.key(0))
    try:
        y = layer({cue.O3(0, 1): jnp.ones((5, 2, 1))}, jnp.array([2, 3], jnp.int32))
    except Exception as exc:
        skip_if_kernel_unavailable(exc)
    assert y[cue.O3(0, 1)].shape == (5, 3, 1)


def test_message_passing_and_symmetric_contraction_shape():
    irreps_in = cue.Irreps(cue.O3, "2x0e")
    irreps_sh = cue.Irreps(cue.O3, "1x0e + 1x1o")
    interaction = cue.Irreps(cue.O3, "0e+1o")
    mp = MessagePassing(irreps_in, irreps_sh, 2 * interaction, 0.1)
    node_feats = {cue.O3(0, 1): jnp.ones((4, 2, 1))}
    sph = {
        cue.O3(0, 1): jnp.ones((6, 1, 1)),
        cue.O3(1, -1): jnp.ones((6, 1, 3)),
    }
    senders = jnp.array([0, 1, 2, 3, 0, 1], jnp.int32)
    receivers = jnp.array([1, 2, 3, 0, 2, 3], jnp.int32)
    try:
        h = mp(
            jnp.ones((6, mp.weight_numel)),
            node_feats,  # ty: ignore[invalid-argument-type]
            sph,  # ty: ignore[invalid-argument-type]
            senders,
            receivers,
            4,
        )
        sc = SymmetricContraction(
            mp.irreps_out,
            2 * cue.Irreps(cue.O3, "0e"),
            correlation=2,
            num_species=2,
            num_features=2,
            key=jax.random.key(1),
        )
        out = sc(h, jnp.array([2, 2], jnp.int32))
    except Exception as exc:
        skip_if_kernel_unavailable(exc)
    assert out[cue.O3(0, 1)].shape == (4, 2, 1)
