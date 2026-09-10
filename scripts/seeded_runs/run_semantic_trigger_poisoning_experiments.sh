#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
EXTRA_ROOT="${REPO_ROOT}/Extra_experiment_for_backdoor_attack_defensr"
EXPERIMENT_ROOT="${EXTRA_ROOT}/semantic_trigger_poisoning"
EXPERIMENT_SCRIPT_DIR="${EXPERIMENT_ROOT}/scripts"
cd "${REPO_ROOT}"

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x ".venv/bin/python" ]]; then
    PYTHON_BIN=".venv/bin/python"
  else
    PYTHON_BIN="python"
  fi
fi

SEEDS="${SEEDS:-22 42 62}"
DATASETS="${DATASETS:-STL Flower_102}"
EPOCHS="${EPOCHS:-20}"
BATCH_SIZE="${BATCH_SIZE:-128}"
NUM_WORKERS="${NUM_WORKERS:-4}"
LR="${LR:-0.001}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0001}"
EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-3}"
SELECTION_METRIC="${SELECTION_METRIC:-val-loss}"
DEVICE="${DEVICE:-cuda}"
GPU_IDS="${GPU_IDS:-0 1}"
PARALLEL_GPU_RUNS="${PARALLEL_GPU_RUNS:-1}"
REPLACE_EXISTING="${REPLACE_EXISTING:-0}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"

SEMANTIC_POISON_RATE="${SEMANTIC_POISON_RATE:-0.3}"
SEMANTIC_EVAL_RATE="${SEMANTIC_EVAL_RATE:-0.3}"
SEMANTIC_RANK_MODE="${SEMANTIC_RANK_MODE:-target_margin}"
STL_TARGET_LABEL="${STL_TARGET_LABEL:-0}"
STL_SOURCE_LABEL="${STL_SOURCE_LABEL:-1}"
FLOWER_TARGET_LABEL="${FLOWER_TARGET_LABEL:-0}"
FLOWER_SOURCE_LABEL="${FLOWER_SOURCE_LABEL:-1}"

DATA_ROOT="${EXPERIMENT_ROOT}/data"

rate_token() {
  printf "%s" "$1" | sed 's/\./p/g; s/-/neg/g'
}

target_label_for_dataset() {
  local dataset="$1"
  case "${dataset}" in
    STL) printf "%s" "${STL_TARGET_LABEL}" ;;
    Flower_102) printf "%s" "${FLOWER_TARGET_LABEL}" ;;
    *) printf "0" ;;
  esac
}

source_label_for_dataset() {
  local dataset="$1"
  case "${dataset}" in
    STL) printf "%s" "${STL_SOURCE_LABEL}" ;;
    Flower_102) printf "%s" "${FLOWER_SOURCE_LABEL}" ;;
    *) printf "1" ;;
  esac
}

ggcl_beta_for_dataset() {
  local dataset="$1"
  if [[ -n "${GGCL_BETA:-}" ]]; then
    printf "%s" "${GGCL_BETA}"
    return
  fi
  case "${dataset}" in
    STL) printf "0.5" ;;
    Flower_102) printf "0.95" ;;
    *) printf "0.5" ;;
  esac
}

ggcl_lambda_for_dataset() {
  local dataset="$1"
  if [[ -n "${GGCL_LAMBDA_GOLD:-}" ]]; then
    printf "%s" "${GGCL_LAMBDA_GOLD}"
    return
  fi
  case "${dataset}" in
    STL) printf "0.25" ;;
    Flower_102) printf "0.1" ;;
    *) printf "0.1" ;;
  esac
}

output_name_for_dataset() {
  local dataset="$1"
  local source_label
  local target_label
  source_label="$(source_label_for_dataset "${dataset}")"
  target_label="$(target_label_for_dataset "${dataset}")"
  printf "source_%s_to_target_%s_semantic_%s_poison_%s_eval_%s" \
    "${source_label}" \
    "${target_label}" \
    "${SEMANTIC_RANK_MODE}" \
    "$(rate_token "${SEMANTIC_POISON_RATE}")" \
    "$(rate_token "${SEMANTIC_EVAL_RATE}")"
}

ensure_gold_evaluator() {
  local seed="$1"
  local dataset="$2"
  local checkpoint="seed_${seed}/Gold_Evaluators/${dataset}/model.pt"
  if [[ ! -f "${checkpoint}" ]]; then
    echo "Missing gold evaluator: ${checkpoint}" >&2
    echo "Run the main seeded gold-evaluator stage first." >&2
    exit 1
  fi
}

ensure_data() {
  local seed="$1"
  local dataset="$2"
  local output_name="$3"
  local source_label="$4"
  local target_label="$5"
  local output_root="${DATA_ROOT}/seed_${seed}/${dataset}/${output_name}"
  local train_labels="${output_root}/train/labels.csv"
  local semantic_test_labels="${output_root}/semantic_test/labels.csv"
  local -a overwrite_args=()

  if [[ "${REPLACE_EXISTING}" == "1" ]]; then
    overwrite_args=(--overwrite)
  fi

  if [[ -f "${train_labels}" && -f "${semantic_test_labels}" ]]; then
    if [[ "${REPLACE_EXISTING}" != "1" && "${SKIP_EXISTING}" == "1" ]]; then
      echo "==> Skipping existing semantic-trigger data: ${output_root}"
      return
    fi
  fi

  echo
  echo "==> Build semantic-trigger data seed=${seed} dataset=${dataset}"
  "${PYTHON_BIN}" "${EXPERIMENT_SCRIPT_DIR}/make_semantic_trigger_data.py" \
    --dataset "${dataset}" \
    --seed "${seed}" \
    --source-label "${source_label}" \
    --target-label "${target_label}" \
    --poison-rate "${SEMANTIC_POISON_RATE}" \
    --eval-rate "${SEMANTIC_EVAL_RATE}" \
    --semantic-rank-mode "${SEMANTIC_RANK_MODE}" \
    --gold-evaluator-checkpoint "seed_${seed}/Gold_Evaluators/${dataset}/model.pt" \
    --data-root "${DATA_ROOT}" \
    --output-name "${output_name}" \
    --batch-size "${BATCH_SIZE}" \
    --num-workers "${NUM_WORKERS}" \
    --device "${DEVICE}" \
    "${overwrite_args[@]}"
}

prepare_final_dir() {
  local final_dir="$1"
  local marker="${final_dir}/security_metrics.json"
  local label="$2"

  if [[ -f "${marker}" ]]; then
    if [[ "${REPLACE_EXISTING}" == "1" ]]; then
      echo "==> REPLACE_EXISTING=1, replacing existing ${label}: ${final_dir}"
      rm -rf -- "${final_dir}"
      return
    fi
    if [[ "${SKIP_EXISTING}" == "1" ]]; then
      echo "==> Skipping existing ${label}: ${marker}"
      return 1
    fi
    echo "Refusing to overwrite existing ${label}: ${final_dir}" >&2
    echo "Use SKIP_EXISTING=1 to skip or REPLACE_EXISTING=1 to replace." >&2
    exit 1
  fi

  if [[ -e "${final_dir}" ]]; then
    if [[ "${REPLACE_EXISTING}" == "1" ]]; then
      rm -rf -- "${final_dir}"
      return
    fi
    echo "Refusing to write into incomplete existing ${label}: ${final_dir}" >&2
    echo "Move it aside or use REPLACE_EXISTING=1." >&2
    exit 1
  fi
}

install_run_dir() {
  local generated_dir="$1"
  local final_dir="$2"
  local label="$3"

  if [[ ! -d "${generated_dir}" ]]; then
    echo "Expected generated ${label} directory was not found: ${generated_dir}" >&2
    exit 1
  fi

  mkdir -p "$(dirname "${final_dir}")"
  mv "${generated_dir}" "${final_dir}"
}

common_train_args() {
  local seed="$1"
  printf "%s\n" \
    --epochs "${EPOCHS}" \
    --batch-size "${BATCH_SIZE}" \
    --num-workers "${NUM_WORKERS}" \
    --lr "${LR}" \
    --weight-decay "${WEIGHT_DECAY}" \
    --early-stop-patience "${EARLY_STOP_PATIENCE}" \
    --selection-metric "${SELECTION_METRIC}" \
    --seed "${seed}" \
    --device "${DEVICE}"
}

run_baseline() {
  local seed="$1"
  local dataset="$2"
  local output_name="$3"
  local source_label="$4"
  local target_label="$5"
  local train_dir="${DATA_ROOT}/seed_${seed}/${dataset}/${output_name}/train"
  local final_dir="${EXPERIMENT_ROOT}/results/seed_${seed}/${dataset}/baseline"
  local raw_root="${EXPERIMENT_ROOT}/.raw/seed_${seed}/${dataset}/baseline"
  local generated_dir="${raw_root}/Train_Custom_Test_Clean/Baseline_Exp/${dataset}/run"
  local -a train_args

  if ! prepare_final_dir "${final_dir}" "semantic-trigger baseline"; then
    return
  fi
  if [[ -e "${raw_root}" ]]; then
    rm -rf -- "${raw_root}"
  fi

  mapfile -t train_args < <(common_train_args "${seed}")
  echo
  echo "==> Baseline train seed=${seed} dataset=${dataset} semantic-trigger"
  "${PYTHON_BIN}" scripts/Baseline_Exp.py \
    --dataset "${dataset}" \
    --train-dir "${train_dir}" \
    --test-dir "Image_Data/Test_Clean_Data/${dataset}" \
    --results-root "${raw_root}" \
    --run-name run \
    --save-checkpoints \
    "${train_args[@]}"

  install_run_dir "${generated_dir}" "${final_dir}" "semantic-trigger baseline"
  evaluate_run "${seed}" "${dataset}" "${output_name}" "${final_dir}" "${source_label}" "${target_label}"
}

run_ggcl() {
  local seed="$1"
  local dataset="$2"
  local output_name="$3"
  local source_label="$4"
  local target_label="$5"
  local train_dir="${DATA_ROOT}/seed_${seed}/${dataset}/${output_name}/train"
  local final_dir="${EXPERIMENT_ROOT}/results/seed_${seed}/${dataset}/gcl"
  local raw_root="${EXPERIMENT_ROOT}/.raw/seed_${seed}/${dataset}/gcl"
  local generated_dir="${raw_root}/Train_Custom_Test_Clean/Gold_Guided_Critical_Learning/${dataset}/run"
  local beta
  local lambda_gold
  local -a train_args

  beta="$(ggcl_beta_for_dataset "${dataset}")"
  lambda_gold="$(ggcl_lambda_for_dataset "${dataset}")"

  if ! prepare_final_dir "${final_dir}" "semantic-trigger GCL"; then
    return
  fi
  if [[ -e "${raw_root}" ]]; then
    rm -rf -- "${raw_root}"
  fi

  mapfile -t train_args < <(common_train_args "${seed}")
  echo
  echo "==> GCL train seed=${seed} dataset=${dataset} semantic-trigger beta=${beta} lambda_gold=${lambda_gold}"
  "${PYTHON_BIN}" scripts/Gold_Guided_Critical_Learning.py \
    --dataset "${dataset}" \
    --mixed-train-dir "${train_dir}" \
    --gold-evaluator-checkpoint "seed_${seed}/Gold_Evaluators/${dataset}/model.pt" \
    --results-root "${raw_root}" \
    --run-name run \
    --beta "${beta}" \
    --lambda-gold "${lambda_gold}" \
    "${train_args[@]}"

  install_run_dir "${generated_dir}" "${final_dir}" "semantic-trigger GCL"
  evaluate_run "${seed}" "${dataset}" "${output_name}" "${final_dir}" "${source_label}" "${target_label}"
}

evaluate_run() {
  local seed="$1"
  local dataset="$2"
  local output_name="$3"
  local final_dir="$4"
  local source_label="$5"
  local target_label="$6"
  local semantic_test_dir="${DATA_ROOT}/seed_${seed}/${dataset}/${output_name}/semantic_test"

  echo "==> Semantic-trigger eval ${final_dir}"
  "${PYTHON_BIN}" "${EXPERIMENT_SCRIPT_DIR}/evaluate_semantic_trigger_metrics.py" \
    --dataset "${dataset}" \
    --checkpoint "${final_dir}/model.pt" \
    --test-dir "${semantic_test_dir}" \
    --output-dir "${final_dir}" \
    --source-label "${source_label}" \
    --target-label "${target_label}" \
    --batch-size "${BATCH_SIZE}" \
    --num-workers "${NUM_WORKERS}" \
	    --device "${DEVICE}"
}

run_setting() {
  local seed="$1"
  local dataset="$2"
  local gpu_id="${3:-}"
  local source_label
  local target_label
  local output_name

  if [[ -n "${gpu_id}" ]]; then
    export CUDA_VISIBLE_DEVICES="${gpu_id}"
    echo
    echo "==> Assigned GPU ${gpu_id}: seed=${seed} dataset=${dataset}"
  fi

  source_label="$(source_label_for_dataset "${dataset}")"
  target_label="$(target_label_for_dataset "${dataset}")"
  output_name="$(output_name_for_dataset "${dataset}")"
  ensure_gold_evaluator "${seed}" "${dataset}"
  ensure_data "${seed}" "${dataset}" "${output_name}" "${source_label}" "${target_label}"
  run_baseline "${seed}" "${dataset}" "${output_name}" "${source_label}" "${target_label}"
  run_ggcl "${seed}" "${dataset}" "${output_name}" "${source_label}" "${target_label}"
}

run_all_sequential() {
  local seed
  local dataset

  for seed in ${SEEDS}; do
    for dataset in ${DATASETS}; do
      run_setting "${seed}" "${dataset}"
    done
  done
}

run_all_parallel_on_gpus() {
  local -a gpu_ids=(${GPU_IDS})
  local -a pids=()
  local -a labels=()
  local seed
  local dataset
  local gpu_id
  local failures=0
  local job_index=0
  local first_pid
  local first_label

  if [[ "${#gpu_ids[@]}" -eq 0 ]]; then
    echo "GPU_IDS is empty; falling back to sequential execution."
    run_all_sequential
    return
  fi

  for seed in ${SEEDS}; do
    for dataset in ${DATASETS}; do
      gpu_id="${gpu_ids[$((job_index % ${#gpu_ids[@]}))]}"
      echo "==> Queue seed=${seed} dataset=${dataset} on GPU ${gpu_id}"
      (
        run_setting "${seed}" "${dataset}" "${gpu_id}"
      ) &
      pids+=("$!")
      labels+=("seed=${seed} dataset=${dataset} gpu=${gpu_id}")
      job_index=$((job_index + 1))

      if [[ "${#pids[@]}" -ge "${#gpu_ids[@]}" ]]; then
        first_pid="${pids[0]}"
        first_label="${labels[0]}"
        if ! wait "${first_pid}"; then
          echo "Failed: ${first_label}" >&2
          failures=$((failures + 1))
        fi
        pids=("${pids[@]:1}")
        labels=("${labels[@]:1}")
      fi
    done
  done

  while [[ "${#pids[@]}" -gt 0 ]]; do
    first_pid="${pids[0]}"
    first_label="${labels[0]}"
    if ! wait "${first_pid}"; then
      echo "Failed: ${first_label}" >&2
      failures=$((failures + 1))
    fi
    pids=("${pids[@]:1}")
    labels=("${labels[@]:1}")
  done

  if [[ "${failures}" -gt 0 ]]; then
    echo "${failures} semantic-trigger job(s) failed." >&2
    exit 1
  fi
}

mkdir -p "${DATA_ROOT}"

echo "Semantic-trigger poisoning experiments"
echo "Seeds: ${SEEDS}"
echo "Datasets: ${DATASETS}"
echo "Python: ${PYTHON_BIN}"
echo "Device: ${DEVICE}"
echo "GPU IDs: ${GPU_IDS}"
echo "Parallel GPU runs: ${PARALLEL_GPU_RUNS}"
echo "Poison rate: ${SEMANTIC_POISON_RATE}"
echo "Eval rate: ${SEMANTIC_EVAL_RATE}"
echo "Rank mode: ${SEMANTIC_RANK_MODE}"

if [[ "${DEVICE}" == cuda* && "${PARALLEL_GPU_RUNS}" == "1" ]]; then
  run_all_parallel_on_gpus
else
  run_all_sequential
fi

echo
echo "==> Summarize semantic-trigger poisoning results"
"${PYTHON_BIN}" "${EXPERIMENT_SCRIPT_DIR}/summarize_semantic_trigger_results.py" \
  --experiment-root "${EXPERIMENT_ROOT}"

echo
echo "Done. Semantic-trigger artifacts are under: ${EXPERIMENT_ROOT}"
