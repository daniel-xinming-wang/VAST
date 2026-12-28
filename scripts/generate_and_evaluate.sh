#!/bin/bash

# Default parameter values
# model_path=${1:-"Qwen/Qwen3-VL-8B-Thinking"}
model_path=${1:-"zai-org/GLM-4.1V-9B-Thinking"}
vote_num=${2:-1}
dataname=${3:-"MathVMini"}
tensor_parallel_size=${4:-1}
steering_strength=${5:-0.0}
steering_vector_type=${6:-"all"}
adaptive_steering=${7:-"True"}
adaptive_reduce=${8:-"last"}
adaptive_eps=${9:-"1e-6"}
adaptive_alpha=${10:-"2.0"}
# calibration_vector_path=${11:-"./Data/Representation/MathVMini/Qwen3-VL-8B-Thinking_teacher_forced_think/calibration_vectors.npy"}
calibration_vector_path=${11:-"./Data/Representation/MathV_split/GLM-4.1V-9B-Thinking/calibration_vectors.npy"}
prompt_baseline=${12:-"False"}
logit_penalty=${13:-"False"}
logit_penalty_strength=${14:-"3.0"}
logit_penalty_max_len=${15:-"-1"}

model_basename=$(basename "$model_path")
prompt_flag="$(echo "${prompt_baseline}" | tr '[:upper:]' '[:lower:]')"
if [ "${prompt_flag}" = "true" ] || [ "${prompt_flag}" = "1" ]; then
  prompt_tag="prompt"
else
  prompt_tag="standard"
fi
logit_flag="$(echo "${logit_penalty}" | tr '[:upper:]' '[:lower:]')"
if [ "${logit_flag}" = "true" ] || [ "${logit_flag}" = "1" ]; then
  logit_tag="lp${logit_penalty_strength}_m${logit_penalty_max_len}"
else
  logit_tag="nologit"
fi
base_save_path="./Data/Eval/${dataname}/${model_basename}_7_8_9_10_11"
overall_trend_save_path="${base_save_path}/overall_trend_results_${steering_vector_type}_vote_num${vote_num}_${prompt_tag}_${logit_tag}.json"
generation_save_path="${base_save_path}/${dataname}-${model_basename}_${steering_strength}_${steering_vector_type}_eval_vote_num${vote_num}_${adaptive_alpha}_${prompt_tag}_${logit_tag}.json"

if [ "$dataname" = "MATH500" ]; then
  data_path="./Data/Questions/test.jsonl"
  images_root=""
else
  data_path="./Data/Questions/${dataname}.jsonl"
  images_root="./Data/Images/MathV"
fi

# Determine steering directory name without using associative arrays
case "$model_basename" in
  "Qwen3-VL-2B-Thinking"|"Qwen3-VL-4B-Thinking"|"Qwen3-VL-8B-Thinking"|"Qwen3-VL-30B-A3B-Thinking"|"Qwen3-VL-235B-A22B-Thinking")
    mapped_name="$model_basename"
    ;;
  *)
    mapped_name="$model_basename"
    ;;
esac

steering_vector_path="./Data/Representation/Steering_vectors/SPLIT_steering_vectors_image_vs_no_image_glm.npy"

# Disable steering if strength is zero (and not adaptive) or file missing
adaptive_flag="$(echo "${adaptive_steering}" | tr '[:upper:]' '[:lower:]')"
if { [ "${steering_strength}" = "0" ] || [ "${steering_strength}" = "0.0" ]; } \
  && [ "${adaptive_flag}" != "true" ] && [ "${adaptive_flag}" != "1" ]; then
  echo "[info] Steering disabled (strength=${steering_strength}, adaptive=${adaptive_steering}, path=${steering_vector_path})."
  steering_vector_path="Empty"
fi
if [ ! -f "${steering_vector_path}" ]; then
  echo "[info] Steering disabled (missing path=${steering_vector_path})."
  steering_vector_path="Empty"
fi

echo "Running generator.py with following parameters:"
echo "Data path: $data_path"
echo "Model path: $model_path"
echo "Generation save path: $generation_save_path"
echo "Vote num: $vote_num"
echo "Dataset name: $dataname"
echo "Tensor parallel size: $tensor_parallel_size"
echo "Steering vector path: $steering_vector_path"
echo "Steering strength: $steering_strength"
echo "Adaptive steering: $adaptive_steering"
echo "Adaptive alpha/reduce/eps: $adaptive_alpha / $adaptive_reduce / $adaptive_eps"
echo "Images root: $images_root"
#echo "Images root: ./Data/Images/${dataname}"
echo "Calibration vector path: $calibration_vector_path"
echo "Prompt baseline: $prompt_baseline"
echo "Logit penalty: $logit_penalty"
echo "Logit penalty strength/max_len: $logit_penalty_strength / $logit_penalty_max_len"

python generate_and_evaluate_v.py \
  --dataname "$dataname" \
  --data_path "$data_path" \
  --model_path "$model_path" \
  --vote_num "$vote_num" \
  --tensor_parallel_size "$tensor_parallel_size" \
  --base_save_path "$base_save_path" \
  --generation_save_path "$generation_save_path" \
  --overall_trend_save_path "$overall_trend_save_path" \
  --steering_vector_path "$steering_vector_path" \
  --steering_strength "$steering_strength" \
  --adaptive_steering "$adaptive_steering" \
  --adaptive_alpha "$adaptive_alpha" \
  --adaptive_reduce "$adaptive_reduce" \
  --adaptive_eps "$adaptive_eps" \
  --images_root "$images_root" \
  --outputs_dir "./Data/Eval/${dataname}/Outputs" \
  --run_name "${model_basename}_${dataname}_multimodal_${prompt_tag}_${logit_tag}" \
  --calibration_vector_path "$calibration_vector_path" \
  --prompt_baseline "$prompt_baseline" \
  --logit_penalty "$logit_penalty" \
  --logit_penalty_strength "$logit_penalty_strength" \
  --logit_penalty_max_len "$logit_penalty_max_len"
