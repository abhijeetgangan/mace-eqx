import tempfile

import equinox as eqx
import jax
import numpy as np

from mace_eqx.config import MACEConfig
from mace_eqx.mace import MACEModel
from mace_eqx.serialization import load_model, save_model
from mace_eqx.train import count_parameters


def test_save_load_roundtrip():
    config = MACEConfig(
        num_species=3,
        offsets=(0.0, 0.0, 0.0),
        num_layers=1,
        num_features=8,
        interaction_irreps="0e+1o",
        hidden_irreps="0e",
        max_ell=1,
        correlation=1,
        num_radial_basis=4,
        epsilon=0.1,
        skip_connection_first_layer=True,
    )
    model = MACEModel(key=jax.random.key(0), **config.to_model_kwargs())

    with tempfile.NamedTemporaryFile() as f:
        save_model(f.name, model, config)
        loaded, loaded_config = load_model(f.name)

    assert loaded_config == config
    assert count_parameters(loaded) == count_parameters(model)
    for orig, rest in zip(
        jax.tree.leaves(eqx.filter(model, eqx.is_inexact_array)),
        jax.tree.leaves(eqx.filter(loaded, eqx.is_inexact_array)),
    ):
        if orig is not None:
            np.testing.assert_array_equal(orig, rest)
