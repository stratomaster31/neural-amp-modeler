#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
data_config="${DATA_CONFIG:-/home/ignac/nam_data/audios/data.json}"
output_root="${OUTPUT_ROOT:-$repo_root/../experiments/a2-receptive-field}"
accelerator="${ACCELERATOR:-auto}"
python_bin="${PYTHON:-$repo_root/.venv/bin/python}"
nam_full="${NAM_FULL:-$repo_root/.venv/bin/nam-full}"
experiment="${1:-}"

experiments=(
  A_reference
  B_extended
  C_XL
  D_XXL
  E_capacity
  F_convergence
)

usage() {
  printf 'Usage: %s <experiment|all>\n' "$0"
  printf 'Experiments: %s\n' "${experiments[*]}"
  printf 'Environment: DATA_CONFIG, OUTPUT_ROOT, ACCELERATOR (auto|cpu|gpu)\n'
}

if [[ "$experiment" == "--help" || "$experiment" == "-h" ]]; then
  usage
  exit 0
fi

if [[ ! -f "$data_config" ]]; then
  printf 'Data config not found: %s\n' "$data_config" >&2
  exit 1
fi

if [[ ! -x "$python_bin" ]]; then
  python_bin="$(command -v python3 || command -v python || true)"
fi
if [[ ! -x "$nam_full" ]]; then
  nam_full="$(command -v nam-full || true)"
fi
if [[ ! -x "$python_bin" || ! -x "$nam_full" ]]; then
  printf 'Could not find Python and nam-full. Activate the NAM environment or install the package editable.\n' >&2
  exit 1
fi

case "$accelerator" in
  auto|cpu|gpu) ;;
  *)
    printf 'ACCELERATOR must be auto, cpu, or gpu; got %s\n' "$accelerator" >&2
    exit 2
    ;;
esac

if [[ "$experiment" == "all" ]]; then
  selected_experiments=("${experiments[@]}")
else
  selected_experiments=("$experiment")
  found=false
  for candidate in "${experiments[@]}"; do
    if [[ "$candidate" == "$experiment" ]]; then
      found=true
      break
    fi
  done
  if [[ "$found" != true ]]; then
    usage >&2
    exit 2
  fi
fi

temporary_learning_config="$(mktemp)"
trap 'rm -f "$temporary_learning_config"' EXIT

for name in "${selected_experiments[@]}"; do
  experiment_dir="$repo_root/nam_full_configs/experiments/a2_receptive_field/$name"
  model_config="$experiment_dir/model.json"
  learning_config="$experiment_dir/learning.json"
  if [[ ! -f "$model_config" || ! -f "$learning_config" ]]; then
    printf 'Missing model or learning config for %s\n' "$name" >&2
    exit 1
  fi

  "$python_bin" - "$learning_config" \
    "$temporary_learning_config" "$accelerator" <<'PY'
import json
import sys

with open(sys.argv[1]) as fp:
    config = json.load(fp)
config["trainer"]["accelerator"] = sys.argv[3]
with open(sys.argv[2], "w") as fp:
    json.dump(config, fp, indent=4)
    fp.write("\n")
PY

  output_dir="$output_root/$name"
  mkdir -p "$output_dir"
  printf '\nTraining %s (accelerator=%s)\n' "$name" "$accelerator"
  "$nam_full" \
    "$data_config" \
    "$model_config" \
    "$temporary_learning_config" \
    "$output_dir" \
    --no-show
done
