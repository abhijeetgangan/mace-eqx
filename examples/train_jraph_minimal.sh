#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-examples/train_jraph_minimal.yml}"

uv run --extra train mace-eqx-train "$CONFIG"
