#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
exec python "$root/train.py" --config "$root/configs/btcv.yaml" "$@"

