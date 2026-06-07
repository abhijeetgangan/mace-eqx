from typing import Any

import cuequivariance as cue
import cuequivariance_jax as cuex
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from cuequivariance import Irrep
from cuequivariance.group_theory.experimental.mace.symmetric_contractions import (
    symmetric_contraction_ir_dict as mace_symmetric_contraction_ir_dict,
)
from einops import rearrange
from jax import Array

from mace_eqx.eqx_layers import MLP, IrrepsIndexedLinear, IrrepsLinear, SphericalHarmonics
from mace_eqx.radial import radial_basis, scalar_activation


class MessagePassing(eqx.Module):
    """Channelwise tensor product with gather/scatter for message passing."""

    name: str = eqx.field(static=True)
    weight_numel: int = eqx.field(static=True)
    irreps_out: cue.Irreps = eqx.field(static=True)
    poly: Any = eqx.field(static=True)

    def __init__(
        self,
        irreps_in: cue.Irreps,
        irreps_sh: cue.Irreps,
        irreps_out: cue.Irreps,
        epsilon: float,
        *,
        name: str = "tensor_product",
    ):
        self.name = name
        desc = cue.descriptors.channelwise_tensor_product_ir_dict(irreps_in, irreps_sh, irreps_out)
        (self.irreps_out,) = desc.output_irreps
        self.poly = desc.polynomial * epsilon
        self.weight_numel = self.poly.inputs[0].size

    def __call__(
        self,
        weights: Array,
        node_feats: dict[Irrep, Array],
        sph: dict[Irrep, Array],
        senders: Array,
        receivers: Array,
        num_nodes: int,
    ) -> dict[Irrep, Array]:
        poly = self.poly
        w = rearrange(weights, "e (s m) -> e s m", s=poly.inputs[0].num_segments)  # [E, S, mul]
        x1 = jax.tree.map(  # {ir: [N, d, mul]}
            lambda v: rearrange(v, "n m i -> n i m"), node_feats
        )
        x2 = jax.tree.map(lambda v: rearrange(v, "e 1 i -> e i"), sph)  # {ir: [E, d]}

        out_template = {
            ir: jax.ShapeDtypeStruct((num_nodes, desc.num_segments) + desc.segment_shape, w.dtype)
            for (_, ir), desc in zip(self.irreps_out, poly.outputs)
        }
        y = cuex.ir_dict.segmented_polynomial_uniform_1d(
            poly,
            [w, x1, x2],
            out_template,
            input_indices=[None, senders, None],
            output_indices=receivers,
            name=self.name,
        )
        return {  # {ir: [N, mul, d]}
            ir: rearrange(v, "n (i s) m -> n (s m) i", i=ir.dim) for ir, v in y.items()
        }


class SymmetricContraction(eqx.Module):
    """Contract higher-order features using symmetric contraction."""

    w: Array
    num_species: int = eqx.field(static=True)
    irreps_out: cue.Irreps = eqx.field(static=True)
    name: str = eqx.field(static=True)
    projection: tuple[tuple[float, ...], ...] = eqx.field(static=True)
    poly: Any = eqx.field(static=True)

    def __init__(
        self,
        irreps_in: cue.Irreps,
        irreps_out: cue.Irreps,
        correlation: int,
        num_species: int,
        num_features: int,
        *,
        name: str = "symmetric_contraction",
        dtype: Any = jnp.float32,
        key: Array,
    ):
        self.num_species = num_species
        self.irreps_out = irreps_out
        self.name = name

        desc, projection = mace_symmetric_contraction_ir_dict(
            irreps_in, irreps_out, tuple(range(1, correlation + 1))
        )
        projection_array = np.asarray(projection, dtype=np.dtype(dtype))
        self.projection = tuple(tuple(float(x) for x in row) for row in projection_array)
        self.poly = desc.polynomial
        self.w = jax.random.normal(
            key, (num_species, projection_array.shape[0], num_features), dtype
        )

    def __call__(self, x: dict[Irrep, Array], species_counts: Array) -> dict[Irrep, Array]:
        projection = jnp.asarray(self.projection, dtype=self.w.dtype)  # [P, C]
        w = jnp.einsum("zau,ab->zbu", self.w, projection)  # [Z, C, num_features]
        num_nodes = jax.tree.leaves(x)[0].shape[0]
        species_idx = jnp.repeat(  # [num_nodes]
            jnp.arange(self.num_species), species_counts, total_repeat_length=num_nodes
        )

        x = jax.tree.map(lambda v: rearrange(v, "n m i -> n i m"), x)  # {ir: [N, d, mul]}
        out_template = cuex.ir_dict.mul_ir_dict(self.irreps_out, None)
        poly = self.poly
        y = cuex.ir_dict.segmented_polynomial_uniform_1d(
            poly,
            [w, x],
            out_template,
            input_indices=[species_idx, None],
            name=self.name,
        )
        return jax.tree.map(lambda v: rearrange(v, "n i m -> n m i"), y)  # {ir: [N, mul, d]}


class MACELayer(eqx.Module):
    """Single MACE interaction layer."""

    sph: SphericalHarmonics
    linear_up: IrrepsLinear
    message: MessagePassing
    radial_mlp: MLP
    linear_down: IrrepsLinear
    skip: IrrepsIndexedLinear | None
    linZ_first: IrrepsIndexedLinear | None
    sc: SymmetricContraction
    linear_sc: IrrepsLinear
    readout_mlp: IrrepsLinear | None
    readout: IrrepsLinear
    is_last: bool = eqx.field(static=True)
    name: str = eqx.field(static=True)

    def __init__(
        self,
        input_irreps: cue.Irreps,
        interaction_irreps: cue.Irreps,
        hidden_irreps: cue.Irreps,
        output_irreps: cue.Irreps,
        num_species: int,
        num_features: int,
        max_ell: int,
        correlation: int,
        radial_dim: int,
        epsilon: float,
        has_skip: bool,
        has_linZ_first: bool,
        is_last: bool,
        name: str,
        dtype: Any,
        key: Array,
    ):
        self.is_last = is_last
        self.name = name

        hidden_out = (
            hidden_irreps.filter(keep=[ir for _, ir in output_irreps])
            if is_last
            else hidden_irreps
        )
        sph_irreps = cue.Irreps(cue.O3, [(1, cue.O3(L, (-1) ** L)) for L in range(max_ell + 1)])

        keys = iter(jax.random.split(key, 9))
        self.sph = SphericalHarmonics(max_ell)
        self.linear_up = IrrepsLinear(
            input_irreps,
            input_irreps,
            precision=jax.lax.Precision.HIGHEST,
            dtype=dtype,
            key=next(keys),
        )
        self.message = MessagePassing(
            input_irreps,
            sph_irreps,
            num_features * interaction_irreps,
            epsilon,
            name=f"{name}_tensor_product",
        )
        self.radial_mlp = MLP(
            [radial_dim, 64, 64, 64, self.message.weight_numel],
            jax.nn.silu,
            False,
            dtype=dtype,
            key=next(keys),
        )
        self.linear_down = IrrepsLinear(
            self.message.irreps_out,
            num_features * interaction_irreps,
            precision=jax.lax.Precision.HIGHEST,
            dtype=dtype,
            key=next(keys),
        )
        self.skip = (
            IrrepsIndexedLinear(
                input_irreps,
                num_features * hidden_out,
                num_species,
                name=f"{name}_skip",
                dtype=dtype,
                key=next(keys),
            )
            if has_skip
            else None
        )
        self.linZ_first = (
            IrrepsIndexedLinear(
                num_features * interaction_irreps,
                num_features * interaction_irreps,
                num_species,
                name=f"{name}_skip_first",
                dtype=dtype,
                key=next(keys),
            )
            if has_linZ_first
            else None
        )
        self.sc = SymmetricContraction(
            num_features * interaction_irreps,
            num_features * hidden_out,
            correlation,
            num_species,
            num_features,
            name=f"{name}_symmetric_contraction",
            dtype=dtype,
            key=next(keys),
        )
        self.linear_sc = IrrepsLinear(
            num_features * hidden_out,
            num_features * hidden_out,
            precision=jax.lax.Precision.HIGHEST,
            dtype=dtype,
            key=next(keys),
        )

        if is_last:
            readout_irreps = cue.Irreps(cue.O3, "16x0e")
            self.readout_mlp = IrrepsLinear(
                num_features * hidden_out,
                readout_irreps,
                precision=jax.lax.Precision.HIGHEST,
                dtype=dtype,
                key=next(keys),
            )
            self.readout = IrrepsLinear(
                readout_irreps,
                output_irreps,
                precision=jax.lax.Precision.HIGHEST,
                dtype=dtype,
                key=next(keys),
            )
        else:
            self.readout_mlp = None
            self.readout = IrrepsLinear(
                num_features * hidden_out,
                output_irreps,
                precision=jax.lax.Precision.HIGHEST,
                dtype=dtype,
                key=next(keys),
            )

    def __call__(
        self,
        vectors: Array,
        node_feats: dict[Irrep, Array],
        species_counts: Array,
        radial_embed: Array,
        senders: Array,
        receivers: Array,
        num_nodes: int,
    ) -> tuple[dict[Irrep, Array], dict[Irrep, Array]]:
        sph = self.sph(vectors)  # {ir: [num_edges, 1, 2L+1]}
        skip = (  # {ir: [N, mul, ir.dim]} or None
            self.skip(node_feats, species_counts) if self.skip else None
        )

        h = self.linear_up(node_feats)  # {ir: [N, mul, ir.dim]}
        h = self.message(  # {ir: [N, mul, ir.dim]}
            self.radial_mlp(radial_embed), h, sph, senders, receivers, num_nodes
        )
        h = self.linear_down(h)  # {ir: [N, mul, ir.dim]}
        if self.linZ_first is not None:
            h = self.linZ_first(h, species_counts)  # {ir: [N, mul, ir.dim]}
        h = self.sc(h, species_counts)  # {ir: [N, mul, ir.dim]}
        h = self.linear_sc(h)  # {ir: [N, mul, ir.dim]}

        if skip is not None:
            h = cuex.ir_dict.irreps_add(h, skip)  # {ir: [N, mul, ir.dim]}

        out = h  # {ir: [N, mul, ir.dim]}
        if self.is_last:
            assert self.readout_mlp is not None
            out = scalar_activation(self.readout_mlp(out), jax.nn.silu)  # {0e: [N, 16, 1]}
        out = self.readout(out)  # {0e: [N, 1, 1]}

        return out, h


class MACEModel(eqx.Module):
    """MACE model for molecular property prediction.

    Public methods:
        node_energies: Compute per-node energies for a flat graph batch.
        __call__: Compute graph energies and node forces from a batch.
    """

    embedding: Array
    layers: tuple[MACELayer, ...]
    offsets: tuple[float, ...] = eqx.field(static=True)
    num_species: int = eqx.field(static=True)
    cutoff: float = eqx.field(static=True)
    num_radial_basis: int = eqx.field(static=True)
    radial_polynomial_p: int = eqx.field(static=True)

    def __init__(
        self,
        offsets: np.ndarray | list[float] | tuple[float, ...],
        num_species: int,
        cutoff: float,
        num_layers: int,
        num_features: int,
        interaction_irreps: cue.Irreps,
        hidden_irreps: cue.Irreps,
        max_ell: int,
        correlation: int,
        num_radial_basis: int,
        epsilon: float,
        skip_connection_first_layer: bool,
        radial_polynomial_p: int = 5,
        *,
        dtype: Any = jnp.float32,
        key: Array,
    ):
        self.offsets = tuple(float(x) for x in np.asarray(offsets).reshape(-1))
        self.num_species = num_species
        self.cutoff = cutoff
        self.num_radial_basis = num_radial_basis
        self.radial_polynomial_p = radial_polynomial_p

        output_irreps = cue.Irreps(cue.O3, "1x0e")
        full_hidden = hidden_irreps.set_mul(num_features)

        keys = jax.random.split(key, num_layers + 1)
        self.embedding = jax.random.normal(keys[0], (num_species, num_features), dtype)

        layers = []
        for i in range(num_layers):
            is_first, is_last = (i == 0), (i == num_layers - 1)
            input_irreps = full_hidden.filter(keep="0e") if is_first else full_hidden
            has_skip = not is_first or skip_connection_first_layer
            has_linZ_first = is_first and not skip_connection_first_layer

            layers.append(
                MACELayer(
                    input_irreps=input_irreps,
                    interaction_irreps=interaction_irreps,
                    hidden_irreps=hidden_irreps,
                    output_irreps=output_irreps,
                    num_species=num_species,
                    num_features=num_features,
                    max_ell=max_ell,
                    correlation=correlation,
                    radial_dim=num_radial_basis,
                    epsilon=epsilon,
                    has_skip=has_skip,
                    has_linZ_first=has_linZ_first,
                    is_last=is_last,
                    name=f"layer_{i}",
                    dtype=dtype,
                    key=keys[i + 1],
                )
            )
        self.layers = tuple(layers)

    def node_energies(
        self,
        edge_vectors: Array,
        node_species: Array,
        senders: Array,
        receivers: Array,
        species_counts: Array,
        edge_mask: Array,
    ) -> Array:
        """Compute per-node energies for a species-sorted flat graph batch.

        Args:
            edge_vectors: Edge displacements `positions[receivers] - positions[senders]`,
                shape `(num_edges, 3)`.
            node_species: Species indices in species-sorted node order, shape `(num_nodes,)`.
            senders: Sender node indices in species-sorted node order, shape `(num_edges,)`.
            receivers: Receiver node indices in species-sorted node order, shape `(num_edges,)`.
            species_counts: Number of nodes for each species, shape `(num_species,)`.
            edge_mask: Boolean edge mask, shape `(num_edges,)`.

        Returns:
            Per-node energies in species-sorted node order, including species offsets.
        """
        edge_mask = edge_mask[:, None]  # [num_edges, 1]
        num_nodes = node_species.shape[0]

        node_feats_array = jnp.repeat(  # [num_nodes, num_features]
            self.embedding,
            species_counts,
            axis=0,
            total_repeat_length=num_nodes,
        )
        node_feats: dict[Irrep, Array] = {
            cue.O3(0, 1): (node_feats_array / jnp.sqrt(self.num_species))[:, :, None]
        }

        radial_embed = jax.vmap(  # [num_edges, num_radial_basis]
            lambda r: radial_basis(
                jnp.linalg.norm(r),
                self.cutoff,
                self.num_radial_basis,
                self.radial_polynomial_p,
            )
        )(edge_vectors)
        radial_embed = jnp.where(edge_mask, radial_embed, 0.0)  # [num_edges, num_radial_basis]
        atom_energies = jnp.zeros(num_nodes, edge_vectors.dtype)  # [num_nodes]

        for layer in self.layers:
            out, node_feats = layer(
                edge_vectors,
                node_feats,
                species_counts,
                radial_embed,
                senders,
                receivers,
                num_nodes,
            )
            atom_energies = atom_energies + jnp.squeeze(  # [num_nodes]
                next(iter(out.values())), (-1, -2)
            )

        atom_energies = atom_energies + jnp.repeat(  # [num_nodes]
            jnp.asarray(self.offsets, atom_energies.dtype),
            species_counts,
            total_repeat_length=num_nodes,
        )

        return atom_energies

    def __call__(
        self,
        batch: dict[str, Array],
        *,
        compute_forces: bool = True,
        compute_virials: bool = False,
    ) -> tuple[Array, ...]:
        """Compute graph energies and optionally node forces/virials.

        `batch` must use the explicit flat graph keys documented in the README.
        When `compute_forces` is true, forces are computed as gradients of the
        total energy with respect to `batch["edge_vectors"]`, then scattered back
        to the original node order. When false, only graph energies are returned.
        When `compute_virials` is true, graph virials `V` are computed from
        edge-vector gradients and appended to the return tuple.
        """
        edge_vectors = batch["edge_vectors"]  # [num_edges, 3]
        node_species = batch["node_species"]  # [num_nodes]
        senders = batch["senders"]  # [num_edges]
        receivers = batch["receivers"]  # [num_edges]
        node_graph_index = batch["node_graph_index"]  # [num_nodes]
        graph_node_counts = batch["graph_node_counts"]  # [num_graphs]
        edge_mask = batch["edge_mask"]
        num_graphs = graph_node_counts.shape[0]

        species_sort_perm = jnp.argsort(node_species)  # [num_nodes]
        node_species = node_species[species_sort_perm]  # [num_nodes]
        node_graph_index = node_graph_index[species_sort_perm]  # [num_nodes]
        inverse_species_sort_perm = (
            jnp.zeros_like(species_sort_perm)
            .at[species_sort_perm]
            .set(jnp.arange(species_sort_perm.shape[0]))
        )  # [num_nodes]
        species_sorted_senders = inverse_species_sort_perm[senders]  # [num_edges]
        species_sorted_receivers = inverse_species_sort_perm[receivers]  # [num_edges]
        species_counts = jnp.zeros((self.num_species,), jnp.int32).at[node_species].add(1)  # [Z]

        if not compute_forces and not compute_virials:
            atom_energies = self.node_energies(  # [num_nodes]
                edge_vectors,
                node_species,
                species_sorted_senders,
                species_sorted_receivers,
                species_counts,
                edge_mask,
            )
            E = jnp.zeros(num_graphs, atom_energies.dtype).at[node_graph_index].add(atom_energies)
            return (E,)

        def total_energy(edge_vectors: Array) -> tuple[Array, Array]:
            atom_energies = self.node_energies(  # [num_nodes]
                edge_vectors,
                node_species,
                species_sorted_senders,
                species_sorted_receivers,
                species_counts,
                edge_mask,
            )
            return jnp.sum(atom_energies), atom_energies  # scalar, [num_nodes]

        forces, atom_energies = jax.grad(total_energy, has_aux=True)(
            edge_vectors
        )  # [num_edges, 3], [num_nodes]
        forces = jnp.where(edge_mask[:, None], forces, 0.0)  # [num_edges, 3]

        E = (
            jnp.zeros(num_graphs, atom_energies.dtype).at[node_graph_index].add(atom_energies)
        )  # [num_graphs]
        F = jnp.zeros((atom_energies.shape[0], 3), atom_energies.dtype)  # [num_nodes, 3]
        if compute_forces:
            F = (
                F.at[species_sorted_senders]
                .add(forces)
                .at[species_sorted_receivers]
                .add(-forces)[inverse_species_sort_perm]
            )

        if compute_virials:
            edge_virials = -jnp.einsum("ei,ej->eij", forces, edge_vectors)  # [num_edges, 3, 3]
            edge_virials = jnp.where(edge_mask[:, None, None], edge_virials, 0.0)
            edge_graph_index = node_graph_index[species_sorted_senders]  # [num_edges]
            V = (
                jnp.zeros((num_graphs, 3, 3), edge_virials.dtype)
                .at[edge_graph_index]
                .add(edge_virials)
            )  # [num_graphs, 3, 3]
            V = 0.5 * (V + jnp.swapaxes(V, -1, -2))
            return E, F, V

        return E, F
