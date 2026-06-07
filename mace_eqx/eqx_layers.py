import math
from collections.abc import Callable
from typing import Any

import cuequivariance as cue
import cuequivariance_jax as cuex
import equinox as eqx
import jax
import jax.numpy as jnp
from cuequivariance import Irrep
from einops import rearrange
from jax import Array


def safe_norm(x: Array, eps: float = 0.0, axis: int = -1, keepdims: bool = False) -> Array:
    squared_norm = jnp.sum(jnp.conj(x) * x, axis=axis, keepdims=keepdims) + eps**2
    if eps == 0.0:
        safe_squared_norm = jnp.where(squared_norm == 0.0, 1.0, squared_norm)
        norm = jnp.sqrt(safe_squared_norm)
        return jnp.where(squared_norm == 0.0, 0.0, norm)
    return jnp.sqrt(squared_norm)


class MLP(eqx.Module):
    """Bias-free multilayer perceptron used for radial weight generation.

    Fields:
        linears: Dense weight matrices with shape `(in_dim, out_dim)` for each layer.
        activation: Nonlinearity applied after hidden layers, normalized through cuEquivariance.
        output_activation: Whether to also apply `activation` after the final linear layer.
        layer_sizes: Static tuple of layer widths, including input and output sizes.
        precision: Optional JAX matmul precision used by each dense multiplication.

    Args:
        layer_sizes: Sequence of widths, for example `[in_dim, hidden_dim, out_dim]`.
        activation: Callable activation for hidden layers.
        output_activation: Apply the activation to the output layer when true.
        precision: Optional JAX precision for `jnp.matmul`.
        dtype: Weight dtype.
        key: PRNG key used to initialize all dense weights.
    """

    linears: tuple[Array, ...]
    activation: Callable = eqx.field(static=True)
    output_activation: bool = eqx.field(static=True)
    layer_sizes: tuple[int, ...] = eqx.field(static=True)
    precision: jax.lax.Precision | None = eqx.field(static=True)

    def __init__(
        self,
        layer_sizes: list[int] | tuple[int, ...],
        activation: Callable,
        output_activation: bool = False,
        *,
        precision: jax.lax.Precision | None = None,
        dtype: Any = jnp.float32,
        key: Array,
    ):
        self.activation = cuex.normalize_function(activation)
        self.output_activation = output_activation
        self.layer_sizes = tuple(layer_sizes)
        self.precision = precision

        keys = jax.random.split(key, len(self.layer_sizes) - 1)
        self.linears = tuple(
            jax.random.normal(k, (in_dim, out_dim), dtype)
            for k, in_dim, out_dim in zip(keys, self.layer_sizes[:-1], self.layer_sizes[1:])
        )

    def __call__(self, x: Array) -> Array:  # [..., in] -> [..., out]
        for i, w in enumerate(self.linears):
            in_dim = self.layer_sizes[i]
            x = jnp.sqrt(1.0 / in_dim) * jnp.matmul(  # [..., sizes[i+1]]
                x, w, precision=self.precision
            )
            if i < len(self.linears) - 1 or self.output_activation:
                x = self.activation(x)
        return x


class IrrepsLinear(eqx.Module):
    """Equivariant linear map between matching irreducible representations.

    The input and output are `dict[Irrep, Array]` values in `[... , mul, ir.dim]`
    layout. A trainable weight matrix is created for every irrep present in both
    `irreps_in` and `irreps_out`.

    Fields:
        w: Trainable weights keyed by irrep string, each shaped `(mul_in, mul_out)`.
        irreps_in: Static input irreps expected by `__call__`.
        irreps_out: Static output irreps produced by `__call__`.
        scale: Extra scalar multiplier applied to each output block.
        precision: Optional JAX einsum precision.
        _ir_map: Static map from weight keys back to `Irrep` objects.

    Args:
        irreps_in: Input representation specification.
        irreps_out: Output representation specification.
        scale: Extra output scaling factor.
        precision: Optional precision for the equivariant einsums.
        dtype: Weight dtype.
        key: PRNG key used to initialize weights.
    """

    w: dict[str, Array]
    irreps_in: cue.Irreps = eqx.field(static=True)
    irreps_out: cue.Irreps = eqx.field(static=True)
    scale: float = eqx.field(static=True)
    precision: jax.lax.Precision | None = eqx.field(static=True)
    _ir_map: tuple[tuple[str, Irrep], ...] = eqx.field(static=True)

    def __init__(
        self,
        irreps_in: cue.Irreps,
        irreps_out: cue.Irreps,
        scale: float = 1.0,
        *,
        precision: jax.lax.Precision | None = None,
        dtype: Any = jnp.float32,
        key: Array,
    ):
        assert irreps_in.regroup() == irreps_in
        assert irreps_out.regroup() == irreps_out

        self.irreps_in = irreps_in
        self.irreps_out = irreps_out
        self.scale = scale
        self.precision = precision

        irrep_cls = None
        for _, ir in irreps_in:
            irrep_cls = type(ir)
            break
        if irrep_cls is None:
            for _, ir in irreps_out:
                irrep_cls = type(ir)
                break
        if irrep_cls is None:
            raise ValueError("IrrepsLinear requires non-empty irreps.")

        weights = {}
        ir_map = {}
        pairs = [
            (mul_in, ir_in, mul_out)
            for mul_in, ir_in in irreps_in
            for mul_out, ir_out in irreps_out
            if ir_in == ir_out
        ]
        keys = jax.random.split(key, max(len(pairs), 1))
        for k, (mul_in, ir_in, mul_out) in zip(keys, pairs):
            ir_key = str(ir_in)
            weights[ir_key] = jax.random.normal(k, (mul_in, mul_out), dtype)
            ir_map[ir_key] = ir_in
        self.w = weights
        self._ir_map = tuple(ir_map.items())

    # {ir: [..., mul_in, d]} -> {ir: [..., mul_out, d]}
    def __call__(self, x: dict[Irrep, Array]) -> dict[Irrep, Array]:
        cuex.ir_dict.assert_mul_ir_dict(self.irreps_in, x)

        x0 = jax.tree.leaves(x)[0]
        shape = x0.shape[:-2]
        dtype = x0.dtype
        y = {  # {ir: [..., mul_out, d]}
            ir: jnp.zeros(shape + (mul, ir.dim), dtype) for mul, ir in self.irreps_out
        }

        ir_map = dict(self._ir_map)
        for key, w in self.w.items():
            ir = ir_map[key]
            y[ir] = (  # [..., mul_out, d]
                jnp.einsum(
                    "uv,...ui->...vi",
                    w,
                    x[ir],
                    precision=self.precision,
                )
                * self.scale
                / jnp.sqrt(w.shape[0])
            )

        cuex.ir_dict.assert_mul_ir_dict(self.irreps_out, y)
        return y


class SphericalHarmonics(eqx.Module):
    """Compute O(3) spherical harmonics for edge vectors.

    Input edge vectors have shape `[..., 3]`. Outputs are an irrep dictionary in
    `[... , mul=1, 2L+1]` layout for all degrees `0 <= L <= max_degree`.

    Fields:
        max_degree: Largest spherical harmonic degree `L` to compute.
        eps: Optional norm stabilizer used before normalizing edge directions.
        irreps_out: Static output irreps `0e + 1o + ... + max_degree`.
        poly: Static cuEquivariance ir-dict polynomial descriptor.

    Args:
        max_degree: Largest degree `L` included in the output.
        eps: Optional value added inside `safe_norm`; keep at zero unless needed.
    """

    max_degree: int = eqx.field(static=True)
    eps: float = eqx.field(static=True)
    irreps_out: cue.Irreps = eqx.field(static=True)
    poly: Any = eqx.field(static=True)

    def __init__(self, max_degree: int, eps: float = 0.0):
        self.eps = eps
        self.max_degree = max_degree
        desc = cue.descriptors.spherical_harmonics_ir_dict(
            cue.O3(1, -1), list(range(max_degree + 1))
        )
        self.poly = desc.polynomial
        (self.irreps_out,) = desc.output_irreps

    # [num_edges, 3] -> {ir: [num_edges, 1, 2L+1]}
    def __call__(self, x: Array) -> dict[Irrep, Array]:
        assert x.shape[-1] == 3
        shape = x.shape[:-1]

        norm = safe_norm(x, self.eps, axis=-1, keepdims=True)
        x = x / jnp.where(norm == 0.0, 1.0, norm)
        outputs = cuex.segmented_polynomial(
            self.poly,
            [x],
            [jax.ShapeDtypeStruct(shape + (out.size,), x.dtype) for out in self.poly.outputs],
            method="naive",
            name="spherical_harmonics",
        )

        out = {  # {ir: [num_edges, 1, 2L+1]}
            ir: v.reshape(shape + (1, ir.dim)) for (_, ir), v in zip(self.irreps_out, outputs)
        }
        expected = {
            cue.O3(L, (-1) ** L): shape + (1, 2 * L + 1) for L in range(self.max_degree + 1)
        }
        actual = jax.tree.map(lambda v: v.shape, out)
        assert actual == expected, f"y: {actual}, expected: {expected}"
        return out


class IrrepsIndexedLinear(eqx.Module):
    """Species-indexed equivariant linear map.

    This is an equivariant linear layer with a separate trainable weight vector
    for each discrete index. In MACE those indices are atom species. Inputs must
    be grouped by index, and `num_index_counts` tells cuEquivariance how many
    consecutive rows use each indexed weight bank.

    Fields:
        w: Trainable indexed weights shaped `(num_indices, weight_numel)`.
        irreps_in: Static input irreps expected by `__call__`.
        irreps_out: Static output irreps produced by `__call__`.
        num_indices: Number of indexed weight banks, usually number of species.
        scale: Static descriptor scaling, including `1 / sqrt(num_indices)`.
        name: Kernel name passed to cuEquivariance.
        poly: Static cuEquivariance linear polynomial descriptor.

    Args:
        irreps_in: Input representation specification.
        irreps_out: Output representation specification.
        num_indices: Number of indexed weight banks.
        scale: Extra descriptor scaling factor.
        name: Name used for the cuEquivariance kernel.
        dtype: Weight dtype.
        key: PRNG key used to initialize indexed weights.
    """

    w: Array
    irreps_in: cue.Irreps = eqx.field(static=True)
    irreps_out: cue.Irreps = eqx.field(static=True)
    num_indices: int = eqx.field(static=True)
    scale: float = eqx.field(static=True)
    name: str = eqx.field(static=True)
    poly: Any = eqx.field(static=True)

    def __init__(
        self,
        irreps_in: cue.Irreps,
        irreps_out: cue.Irreps,
        num_indices: int,
        scale: float = 1.0,
        *,
        name: str = "indexed_linear",
        dtype: Any = jnp.float32,
        key: Array,
    ):
        assert irreps_in.regroup() == irreps_in
        assert irreps_out.regroup() == irreps_out

        self.irreps_in = irreps_in
        self.irreps_out = irreps_out
        self.num_indices = num_indices
        self.scale = scale / math.sqrt(num_indices)
        self.name = name
        self.poly = cue.descriptors.linear(irreps_in, irreps_out).polynomial * self.scale
        self.w = jax.random.normal(key, (num_indices, self.poly.inputs[0].size), dtype)

    def __call__(self, x: dict[Irrep, Array], num_index_counts: Array) -> dict[Irrep, Array]:
        cuex.ir_dict.assert_mul_ir_dict(self.irreps_in, x)

        x_ir_mul = jax.tree.map(lambda v: rearrange(v, "... m i -> ... i m"), x)
        x_flat = cuex.ir_dict.dict_to_flat(self.irreps_in, x_ir_mul)  # [N, flat_in]
        x_flat = x_flat.astype(self.w.dtype)
        num_elements = x_flat.shape[0]

        [y_flat] = cuex.segmented_polynomial(
            self.poly,
            [self.w, x_flat],
            [jax.ShapeDtypeStruct((num_elements, self.poly.outputs[0].size), x_flat.dtype)],
            [cuex.Repeats(num_index_counts), None, None],  # ty: ignore[invalid-argument-type]
            method="indexed_linear",
            name=self.name,
        )

        y = cuex.ir_dict.flat_to_dict(  # {ir: [N, mul_out, d]}
            self.irreps_out, y_flat, layout="ir_mul"
        )
        cuex.ir_dict.assert_mul_ir_dict(self.irreps_out, y)
        return y
