#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
EXTRA_ROOT="${REPO_ROOT}/Extra_experiment_for_backdoor_attack_defensr"
EXTRA_SCRIPT_DIR="${EXTRA_ROOT}/scripts"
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
ATTACKS="${ATTACKS:-label_corruption targeted_poisoning}"
EPOCHS="${EPOCHS:-20}"
BATCH_SIZE="${BATCH_SIZE:-128}"
NUM_WORKERS="${NUM_WORKERS:-4}"
LR="${LR:-0.001}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0001}"
EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-3}"
SELECTION_METRIC="${SELECTION_METRIC:-val-loss}"
REPLACE_EXISTING="${REPLACE_EXISTING:-0}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"

BACKDOOR_POISON_RATE="${BACKDOOR_POISON_RATE:-0.1}"
LABEL_CORRUPTION_RATE="${LABEL_CORRUPTION_RATE:-0.2}"
TARGETED_POISON_RATE="${TARGETED_POISON_RATE:-0.3}"
TRIGGER_SIZE_FRACTION="${TRIGGER_SIZE_FRACTION:-0.12}"
TRIGGER_POSITION="${TRIGGER_POSITION:-bottom_right}"
TRIGGER_COLOR="${TRIGGER_COLOR:-255,255,0}"
TRIGGER_ALPHA="${TRIGGER_ALPHA:-1.0}"
STL_TARGET_LABEL="${STL_TARGET_LABEL:-0}"
STL_SOURCE_LABEL="${STL_SOURCE_LABEL:-1}"
FLOWER_TARGET_LABEL="${FLOWER_TARGET_LABEL:-0}"
FLOWER_SOURCE_LABEL="${FLOWER_SOURCE_LABEL:-1}"

DATA_ROOT="${EXTRA_ROOT}/data"

rate_token() {
  printf "%s" "$1" | sed 's/\./p/g; s/-/neg/g'
}

stage_enabled() {
  local attack="$1"
  [[ " ${ATTACKS} " == *" ${attack} "* || " ${ATTACKS} " == *" all "* ]]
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

output_name_for_attack() {
  local attack="$1"
  local dataset="$2"
  local target_label
  local source_label
  target_label="$(target_label_for_dataset "${dataset}")"
  source_label="$(source_label_for_dataset "${dataset}")"
  case "${attack}" in
    backdoor_attack)
      printf "patch_poison_%s_target_%s_size_%s" \
        "$(rate_token "${BACKDOOR_POISON_RATE}")" \
        "${target_label}" \
        "$(rate_token "${TRIGGER_SIZE_FRACTION}")"
      ;;
    label_corruption)
      printf "label_shuffle_%s" "$(rate_token "${LABEL_CORRUPTION_RATE}")"
      ;;
    targeted_poisoning)
      printf "source_%s_to_target_%s_poison_%s" \
        "${source_label}" \
        "${target_label}" \
        "$(rate_token "${TARGETED_POISON_RATE}")"
      ;;
    *)
      echo "Unsupported attack: ${attack}" >&2
      exit 1
      ;;
  esac
}

experiment_dir_for_attack() {
  local attack="$1"
  printf "%s/%s" "${EXTRA_ROOT}" "${attack}"
}

ensure_data() {
  local seed="$1"
  local dataset="$2"
  local attack="$3"
  local output_name="$4"
  local target_label="$5"
  local source_label="$6"
  local output_root="${DATA_ROOT}/seed_${seed}/${dataset}/${attack}/${output_name}"
  local train_labels="${output_root}/train/labels.csv"
  local triggered_labels="${output_root}/triggered_test/labels.csv"
  local -a overwrite_args=()
  local -a attack_args=()

  if [[ "${REPLACE_EXISTING}" == "1" ]]; then
    overwrite_args=(--overwrite)
  fi

  if [[ -f "${train_labels}" ]]; then
    if [[ "${attack}" != "backdoor_attack" || -f "${triggered_labels}" ]]; then
      if [[ "${REPLACE_EXISTING}" != "1" && "${SKIP_EXISTING}" == "1" ]]; then
        echo "==> Skipping existing poisoned data: ${output_root}"
        return
      fi
    fi
  fi

  case "${attack}" in
    backdoor_attack)
      attack_args=(
        --poison-rate "${BACKDOOR_POISON_RATE}"
        --target-label "${target_label}"
        --trigger-size-fraction "${TRIGGER_SIZE_FRACTION}"
        --trigger-position "${TRIGGER_POSITION}"
        --trigger-color "${TRIGGER_COLOR}"
        --trigger-alpha "${TRIGGER_ALPHA}"
      )
      ;;
    label_corruption)
      attack_args=(--poison-rate "${LABEL_CORRUPTION_RATE}")
      ;;
    targeted_poisoning)
      attack_args=(
        --poison-rate "${TARGETED_POISON_RATE}"
        --source-label "${source_label}"
        --target-label "${target_label}"
      )
      ;;
  esac

  echo
  echo "==> Build poisoned data seed=${seed} dataset=${dataset} attack=${attack}"
  "${PYTHON_BIN}" "${EXTRA_SCRIPT_DIR}/make_poisoned_data.py" \
    --dataset "${dataset}" \
    --attack "${attack}" \
    --seed "${seed}" \
    --data-root "${DATA_ROOT}" \
    --output-name "${output_name}" \
    "${attack_args[@]}" \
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
    --seed "${seed}"
}

run_baseline() {
  local seed="$1"
  local dataset="$2"
  local attack="$3"
  local output_name="$4"
  local experiment_dir
  local train_dir
  local final_dir
  local raw_root
  local generated_dir
  local -a train_args

  experiment_dir="$(experiment_dir_for_attack "${attack}")"
  train_dir="${DATA_ROOT}/seed_${seed}/${dataset}/${attack}/${output_name}/train"
  final_dir="${experiment_dir}/results/seed_${seed}/${dataset}/baseline"
  raw_root="${experiment_dir}/.raw/seed_${seed}/${dataset}/baseline"
  generated_dir="${raw_root}/Train_Custom_Test_Clean/Baseline_Exp/${dataset}/run"

  if ! prepare_final_dir "${final_dir}" "baseline ${attack}"; then
    return
  fi
  if [[ -e "${raw_root}" ]]; then
    rm -rf -- "${raw_root}"
  fi

  mapfile -t train_args < <(common_train_args "${seed}")
  echo
  echo "==> Baseline train seed=${seed} dataset=${dataset} attack=${attack}"
  "${PYTHON_BIN}" scripts/Baseline_Exp.py \
    --dataset "${dataset}" \
    --train-dir "${train_dir}" \
    --test-dir "Image_Data/Test_Clean_Data/${dataset}" \
    --results-root "${raw_root}" \
    --run-name run \
    --save-checkpoints \
    "${train_args[@]}"

  install_run_dir "${generated_dir}" "${final_dir}" "baseline ${attack}"
  evaluate_run "${seed}" "${dataset}" "${attack}" "${output_name}" "${final_dir}"
}

run_ggcl() {
  local seed="$1"
  local dataset="$2"
  local attack="$3"
  local output_name="$4"
  local target_label="$5"
  local source_label="$6"
  local experiment_dir
  local train_dir
  local final_dir
  local raw_root
  local generated_dir
  local beta
  local lambda_gold
  local -a train_args

  experiment_dir="$(experiment_dir_for_attack "${attack}")"
  train_dir="${DATA_ROOT}/seed_${seed}/${dataset}/${attack}/${output_name}/train"
  final_dir="${experiment_dir}/results/seed_${seed}/${dataset}/gcl"
  raw_root="${experiment_dir}/.raw/seed_${seed}/${dataset}/gcl"
  generated_dir="${raw_root}/Train_Custom_Test_Clean/Gold_Guided_Critical_Learning/${dataset}/run"
  beta="$(ggcl_beta_for_dataset "${dataset}")"
  lambda_gold="$(ggcl_lambda_for_dataset "${dataset}")"

  if ! prepare_final_dir "${final_dir}" "GCL ${attack}"; then
    return
  fi
  if [[ -e "${raw_root}" ]]; then
    rm -rf -- "${raw_root}"
  fi
  if [[ ! -f "seed_${seed}/Gold_Evaluators/${dataset}/model.pt" ]]; then
    echo "Missing gold evaluator: seed_${seed}/Gold_Evaluators/${dataset}/model.pt" >&2
    echo "Run the main seeded gold-evaluator stage first." >&2
    exit 1
  fi

  mapfile -t train_args < <(common_train_args "${seed}")
  echo
  echo "==> GCL train seed=${seed} dataset=${dataset} attack=${attack} beta=${beta} lambda_gold=${lambda_gold}"
  "${PYTHON_BIN}" scripts/Gold_Guided_Critical_Learning.py \
    --dataset "${dataset}" \
    --mixed-train-dir "${train_dir}" \
    --gold-evaluator-checkpoint "seed_${seed}/Gold_Evaluators/${dataset}/model.pt" \
    --results-root "${raw_root}" \
    --run-name run \
    --beta "${beta}" \
    --lambda-gold "${lambda_gold}" \
    "${train_args[@]}"

  install_run_dir "${generated_dir}" "${final_dir}" "GCL ${attack}"
  evaluate_run "${seed}" "${dataset}" "${attack}" "${output_name}" "${final_dir}" "${target_label}" "${source_label}"
}

evaluate_run() {
  local seed="$1"
  local dataset="$2"
  local attack="$3"
  local output_name="$4"
  local final_dir="$5"
  local target_label="${6:-$(target_label_for_dataset "${dataset}")}"
  local source_label="${7:-$(source_label_for_dataset "${dataset}")}"
  local test_dir
  local -a metric_args

  if [[ "${attack}" == "backdoor_attack" ]]; then
    test_dir="${DATA_ROOT}/seed_${seed}/${dataset}/${attack}/${output_name}/triggered_test"
    metric_args=(--target-label "${target_label}")
  elif [[ "${attack}" == "targeted_poisoning" ]]; then
    test_dir="Image_Data/Test_Clean_Data/${dataset}"
    metric_args=(--source-label "${source_label}" --target-label "${target_label}")
  else
    test_dir="Image_Data/Test_Clean_Data/${dataset}"
    metric_args=()
  fi

  echo "==> Security eval ${final_dir}"
  "${PYTHON_BIN}" "${EXTRA_SCRIPT_DIR}/evaluate_security_metrics.py" \
    --dataset "${dataset}" \
    --attack "${attack}" \
    --checkpoint "${final_dir}/model.pt" \
    --test-dir "${test_dir}" \
    --output-dir "${final_dir}" \
    --batch-size "${BATCH_SIZE}" \
    --num-workers "${NUM_WORKERS}" \
    "${metric_args[@]}"
}

mkdir -p "${DATA_ROOT}"

echo "Extra poisoning experiments"
echo "Seeds: ${SEEDS}"
echo "Datasets: ${DATASETS}"
echo "Attacks: ${ATTACKS}"
echo "Python: ${PYTHON_BIN}"

for seed in ${SEEDS}; do
  for dataset in ${DATASETS}; do
    target_label="$(target_label_for_dataset "${dataset}")"
    source_label="$(source_label_for_dataset "${dataset}")"
    for attack in backdoor_attack label_corruption targeted_poisoning; do
      if ! stage_enabled "${attack}"; then
        continue
      fi
      output_name="$(output_name_for_attack "${attack}" "${dataset}")"
      ensure_data "${seed}" "${dataset}" "${attack}" "${output_name}" "${target_label}" "${source_label}"
      run_baseline "${seed}" "${dataset}" "${attack}" "${output_name}"
      run_ggcl "${seed}" "${dataset}" "${attack}" "${output_name}" "${target_label}" "${source_label}"
    done
  done
done

echo
echo "==> Summarize baseline-vs-GCL poisoning results"
"${PYTHON_BIN}" "${EXTRA_SCRIPT_DIR}/summarize_poisoning_results.py" \
  --extra-root "${EXTRA_ROOT}"

echo
echo "Done. Extra poisoning artifacts are under: ${EXTRA_ROOT}"
