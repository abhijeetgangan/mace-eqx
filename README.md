# MACE-EQX

Standalone Equinox implementation of MACE using `cuequivariance_jax`.

## Install

```bash
uv sync --extra train --extra test
```

## Training

```bash
python examples/benchmark_mace_eqx.py --model MP-S --dtype float32
uv run --extra train mace-eqx-train examples/train_jraph_minimal.yml
uv run --extra train mace-eqx-train examples/train_jraph_multigpu.yml
```

## Checks

```bash
uv run --extra train --extra test pytest
uv run --extra lint --extra train --extra test prek run --all-files
```

```bash
uv tool install prek
```

or edit `.git/hooks/pre-commit` to invoke `prek` through this project:

```sh
uv run --extra lint --extra train --extra test prek run --hook-stage pre-commit
```

## Note

`cuequivariance` and `cuequivariance-jax` are pinned to a Git commit from
NVIDIA/cuEquivariance `main` because this project needs unreleased ir-dict APIs.
For CUDA kernels, install `.[cuda]`; for development, install `.[dev]`.