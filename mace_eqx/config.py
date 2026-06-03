from dataclasses import asdict, dataclass
from typing import Any

import cuequivariance as cue
import jax.numpy as jnp
import numpy as np

MODEL_SIZES = ("MP-S", "MP-M", "MP-L", "OFF-S", "OFF-M", "OFF-L")


@dataclass(frozen=True)
class MACEConfig:
    num_species: int
    offsets: tuple[float, ...]
    cutoff: float = 5.0
    num_layers: int = 2
    num_features: int = 128
    interaction_irreps: str = "0e+1o+2e+3o"
    hidden_irreps: str = "0e"
    max_ell: int = 3
    correlation: int = 3
    num_radial_basis: int = 8
    radial_polynomial_p: int = 5
    epsilon: float = 0.05
    skip_connection_first_layer: bool = True
    dtype: str = "float32"

    def to_model_kwargs(self) -> dict[str, Any]:
        return {
            "num_species": self.num_species,
            "offsets": np.asarray(self.offsets),
            "cutoff": self.cutoff,
            "num_layers": self.num_layers,
            "num_features": self.num_features,
            "interaction_irreps": cue.Irreps(cue.O3, self.interaction_irreps),
            "hidden_irreps": cue.Irreps(cue.O3, self.hidden_irreps),
            "max_ell": self.max_ell,
            "correlation": self.correlation,
            "num_radial_basis": self.num_radial_basis,
            "radial_polynomial_p": self.radial_polynomial_p,
            "epsilon": self.epsilon,
            "skip_connection_first_layer": self.skip_connection_first_layer,
            "dtype": getattr(jnp, self.dtype),
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MACEConfig":
        data = dict(data)
        data["offsets"] = tuple(float(x) for x in data["offsets"])
        return cls(**data)


def preset_config(
    model_size: str,
    *,
    num_species: int = 50,
    avg_num_neighbors: float = 20.0,
    dtype: str = "float32",
) -> MACEConfig:
    if model_size not in MODEL_SIZES:
        raise ValueError(f"Unknown model size {model_size!r}; expected one of {MODEL_SIZES}")

    prefix = model_size.split("-")[0]
    return MACEConfig(
        num_layers=2,
        num_features={
            "MP-S": 128,
            "MP-M": 128,
            "MP-L": 128,
            "OFF-S": 64 + 32,
            "OFF-M": 128,
            "OFF-L": 128 + 64,
        }[model_size],
        num_species=num_species,
        max_ell=3,
        correlation=3,
        num_radial_basis=8,
        interaction_irreps="0e+1o+2e+3o",
        hidden_irreps={
            "MP-S": "0e",
            "MP-M": "0e+1o",
            "MP-L": "0e+1o+2e",
            "OFF-S": "0e",
            "OFF-M": "0e+1o",
            "OFF-L": "0e+1o+2e",
        }[model_size],
        offsets=tuple(float(0.0) for _ in range(num_species)),
        cutoff=5.0,
        epsilon=1.0 / avg_num_neighbors,
        skip_connection_first_layer=(prefix == "MP"),
        dtype=dtype,
    )
