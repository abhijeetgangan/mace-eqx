import json
from pathlib import Path

import equinox as eqx
import jax

from mace_eqx.config import MACEConfig
from mace_eqx.mace import MACEModel


def save_model(path: str | Path, model: MACEModel, config: MACEConfig) -> None:
    """Save a model and the config needed to reconstruct its structure."""
    with Path(path).open("wb") as f:
        f.write((json.dumps(config.to_dict()) + "\n").encode())
        eqx.tree_serialise_leaves(f, model)


def load_model(path: str | Path, key: jax.Array | None = None) -> tuple[MACEModel, MACEConfig]:
    """Load a model saved with `save_model`."""
    if key is None:
        key = jax.random.key(0)

    with Path(path).open("rb") as f:
        config = MACEConfig.from_dict(json.loads(f.readline().decode()))
        model = MACEModel(key=key, **config.to_model_kwargs())
        model = eqx.tree_deserialise_leaves(f, model)
    return model, config
