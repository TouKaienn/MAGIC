#!/usr/bin/env bash
# Paper training protocol with source-derived starting rate weights.
# These weights have NOT been recalibrated after the default/coordinate fixes.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash configs/paper_runs.sh [-- additional train.py arguments]

Environment (relative paths are resolved from the repository root):
  DATA              Volume directory (default: ./data)
  RUNS              Output root (default: ./runs/paper_protocol)
  DATASETS          Names separated by spaces or commas (default: magnetic)
                    ionization,chameleon,supernova,asteroids,magnetic,tacc,richtmyer
  SEEDS             Nonnegative integers (default: 42,1,2,3,4)
  DEVICE            PyTorch device (default: cuda:0)
  PYTHON            Python executable (default: python)
  LAMBDA            Optional rate-weight override for all selected datasets
  LAMBDA_<DATASET>   Per-dataset override, e.g. LAMBDA_MAGNETIC
                    LAMBDA takes precedence; asteroids requires an explicit value
  DRY_RUN           1 prints commands without running or creating files (default: 0)

Each output directory is <RUNS>/<dataset>/lambda_<value>/seed_<seed>.
Existing directories are rejected. Additional arguments are passed literally;
use the environment controls for --data, --save_dir, --seed, --device and
--entropy_lambda. Other overrides describe an exploratory configuration.
See docs/reproducibility.md for provenance and experiment coverage.
EOF
}

die() { printf 'paper_runs: %s\n' "$*" >&2; exit 2; }

case "${1:-}" in
  -h|--help) usage; exit 0 ;;
  --) shift ;;
  '') ;;
  *) die 'Pass additional train.py arguments after -- (or use --help).' ;;
esac
extra_args=("$@")
for arg in "${extra_args[@]}"; do
  if [[ "$arg" == --* ]]; then
    option=${arg%%=*}
    for protected in --data --save_dir --seed --device --entropy_lambda; do
      # argparse accepts unambiguous option abbreviations; reject these too.
      [[ "$protected" != "$option"* ]] || die "Use environment controls instead of $arg to preserve run identity."
    done
  fi
done

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$repo_root"
data_dir=${DATA:-./data}
run_root=${RUNS:-./runs/paper_protocol}
python_bin=${PYTHON:-python}
device=${DEVICE:-cuda:0}
dry_run=${DRY_RUN:-0}
[[ "$dry_run" == 0 || "$dry_run" == 1 ]] || die 'DRY_RUN must be 0 or 1.'
dataset_text=${DATASETS:-magnetic}
seed_text=${SEEDS:-42,1,2,3,4}
read -r -a datasets <<< "${dataset_text//,/ }"
read -r -a seeds <<< "${seed_text//,/ }"
(( ${#datasets[@]} > 0 && ${#seeds[@]} > 0 )) || die 'Select at least one dataset and seed.'

declare -A filenames=(
  [ionization]=H+0080_600x248x248_float32.raw
  [chameleon]=chameleon_1024x1024x1080_float32.raw
  [supernova]=Supernova_432x432x432_float32.raw
  [asteroids]=asteroids_1000x1000x1000_float32.raw
  [magnetic]=magnetic_reconnection_512x512x512_float32.nc
  [tacc]=tacc_turbulence_log_norm_1024x1024x1024_float32.raw
  [richtmyer]=richtmyer_meshkov_2048x2048x1920_float32.raw
)
# Provenance: compact source package, configs/paper_runs.sh, 2026-11-30.
# Its asteroids lambda 0.046 is outside the paper's stated range; no substitute.
declare -A starting_lambda=(
  [ionization]=0.01 [chameleon]=0.00115 [supernova]=0.016
  [magnetic]=0.005 [tacc]=0.005 [richtmyer]=0.001
)
declare -A lambdas=() seen_datasets=() seen_seeds=()
for seed in "${seeds[@]}"; do
  [[ "$seed" =~ ^(0|[1-9][0-9]*)$ ]] || die "Invalid seed: $seed"
  [[ -z "${seen_seeds[$seed]:-}" ]] || die "Duplicate seed: $seed"
  seen_seeds[$seed]=1
done
for dataset in "${datasets[@]}"; do
  [[ "$dataset" =~ ^[a-z]+$ ]] || die "Invalid dataset name: $dataset"
  [[ -n "${filenames[$dataset]:-}" ]] || die "Unknown dataset: $dataset"
  [[ -z "${seen_datasets[$dataset]:-}" ]] || die "Duplicate dataset: $dataset"
  seen_datasets[$dataset]=1
  lambda_var="LAMBDA_${dataset^^}"
  lambda=${LAMBDA:-${!lambda_var:-${starting_lambda[$dataset]:-}}}
  [[ -n "$lambda" ]] || die "Set $lambda_var or LAMBDA explicitly for $dataset; see docs/reproducibility.md."
  [[ "$lambda" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][-+]?[0-9]+)?$ ]] || die "Invalid rate weight for $dataset: $lambda"
  lambdas[$dataset]=$lambda
  if [[ "$dry_run" == 0 ]]; then
    [[ -f "$data_dir/${filenames[$dataset]}" ]] || die "Missing input: $data_dir/${filenames[$dataset]}"
  fi
  for seed in "${seeds[@]}"; do
    out_dir="$run_root/$dataset/lambda_$lambda/seed_$seed"
    [[ ! -e "$out_dir" ]] || die "Output already exists: $out_dir (choose a new RUNS root)."
  done
done
if [[ "$dry_run" == 0 ]]; then
  command -v -- "$python_bin" >/dev/null || die "Python executable not found: $python_bin"
fi

for dataset in "${datasets[@]}"; do
  lambda=${lambdas[$dataset]}
  eval_samples=2000000
  [[ "$dataset" != richtmyer ]] || eval_samples=3000000
  for seed in "${seeds[@]}"; do
    out_dir="$run_root/$dataset/lambda_$lambda/seed_$seed"
    cmd=("$python_bin" "$repo_root/train.py"
      --data "$data_dir/${filenames[$dataset]}" --save_dir "$out_dir"
      --seed "$seed" --device "$device" --entropy_lambda "$lambda"
      --feature_grid_shape 16,32,64,128,256 --n_features_per_level 16,8,8,4,4
      --n_layers 2 --nodes_per_layer 64
      --iterations 20000 --points_per_iteration 65536 --lr 0.01 --min_lr 0.00001
      --active_sampling entropy_error --random_portion 0.1
      --active_candidate_multiplier 4 --active_warmup_iterations 1000
      --adaptive_schedule_k 0 --error_rate_blend_alpha 0
      --kd_block_size 4 --kd_n_bins 16 --kd_epsilon 0.01
      --ac_distribution laplace --context_activation gelu
      --multires_context_hidden 16 --multires_context_window 2
      --multires_context_start_level 1 --multires_sample_num 200000
      --init_scale 64 --init_sigma 4 --likelihood_clamp_min 1e-12
      --eval_seed 1234 --eval_sample_num "$eval_samples"
      "${extra_args[@]}")
    printf '%q ' "${cmd[@]}"
    printf '\n'
    if [[ "$dry_run" == 0 ]]; then
      mkdir -p -- "$(dirname -- "$out_dir")"
      mkdir -- "$out_dir"
      { printf '%q ' "${cmd[@]}"; printf '\n'; } > "$out_dir/command.txt"
      "${cmd[@]}" 2>&1 | tee "$out_dir/train.log"
    fi
  done
done
