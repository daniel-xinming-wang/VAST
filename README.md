# VAST: Reducing Overthinking via Visual Alignment Steering in Large Vision–Language Models

VAST steers hidden states during generation to reduce repeated checks for an image that is already present. The repository includes steering and calibration vectors for four models. You can use them directly without extracting embeddings.

## Setup

Run the commands below from the repository root on a Linux machine with a CUDA GPU that supports BF16. Use a fresh Python environment. The custom model implementations depend on **vLLM 0.11.1**.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install vllm==0.11.1 fire datasets pillow jinja2 einops numpy scipy pandas scikit-learn matplotlib tqdm
python -c "import vllm, utils; print(vllm.__version__)"
```

Model weights and benchmark data are downloaded separately. The example below uses Hugging Face for both. Allow enough GPU memory for the model and the default 40,960-token context.

## Compare VAST with the original model on RealWorldQA

Run both commands in the same Bash session. Each evaluates the full test split with one response per question. To try a few examples first, see the local input format below.

```bash
runner=generate_and_evaluate_realworldqa_v.py
model=zai-org/GLM-4.1V-9B-Thinking
out=Data/Eval/RealWorldQA/GLM-4.1V-9B-Thinking
vectors=Data/Representation
direction="$vectors/Steering_vectors/SPLIT_steering_vectors_image_vs_no_image_glm.npy"
calibration="$vectors/MathV_split/GLM-4.1V-9B-Thinking/calibration_vectors.npy"

# Baseline
python "$runner" --model_path="$model" --data_path="" \
  --base_save_path="$out" --overall_trend_save_path="$out/baseline.json" \
  --outputs_dir="$out" --run_name=baseline

# VAST
test -s "$direction" && test -s "$calibration" && \
python "$runner" --model_path="$model" --data_path="" \
  --steering_vector_path="$direction" --calibration_vector_path="$calibration" \
  --adaptive_steering=True --adaptive_alpha=1.5 \
  --base_save_path="$out" --overall_trend_save_path="$out/vast.json" \
  --outputs_dir="$out" --run_name=vast
```

Check the VAST log for both `Loading steering vectors from:` and `Loading calibration vectors from:`. A missing steering file can cause the runner to fall back to baseline inference.

Compare `total_accuracy`, `average_reasoning_token_num`, and `average_time_latency_s` in the two JSON files. The corresponding JSONL files contain per-question predictions. Use a separate output directory for each model and split. Repeating a run can replace earlier results.

### Local input

An empty `--data_path` loads the `test` split of `lmms-lab/RealWorldQA`. To run a small local sample, replace `--data_path=""` in both commands with `--data_path=sample.jsonl --images_root=images`. Supply the referenced images and one JSON object per line, for example:

```json
{"question_id":"1","question":"What color is the car?","image_1":"car.jpg","answer":"red"}
```

## Model settings

The table lists the paper settings. Layer indices are inclusive. The RealWorldQA runner sets indices 7–11 in `create_llm`. For a different model, update the index loop as well as the model, vector paths, and alpha. Other benchmark runners may use different hard-coded indices.

| Model | Vector suffix | Layers | Alpha |
|---|---|---|---|
| Qwen3-VL-2B-Thinking | 2b | 10–12 | 0.5 |
| Qwen3-VL-4B-Thinking | 4b | 10–14 | 1.1 |
| Qwen3-VL-8B-Thinking | 8b | 10–14 | 0.95 |
| GLM-4.1V-9B-Thinking | glm | 7–11 | 1.5 |

Use matching files under `Data/Representation/`:

- `Steering_vectors/SPLIT_steering_vectors_image_vs_no_image_<suffix>.npy`
- `MathV_split/<model-name>/calibration_vectors.npy` (omit the Hugging Face organization)

## Other experiments

- **Evaluation.** The `generate_and_evaluate_*_v.py` files cover RealWorldQA, MMMU, M³CoT, AI2D, V*Bench, and OlympiadBench. MathVision uses `generate_and_evaluate_v.py`. Review the paths and baseline flags in `scripts/` before using the shell wrappers. Some defaults refer to different models.
- **MathVision and OlympiadBench.** Both runners require the external MathVision scorer. Its `is_equal` function must be importable from `Assets.MATHVmain.evaluation.utils`. This module is missing from this release. The RealWorldQA example does not use it.
- **Vector extraction.** For Qwen, run `embed.py` on the same ordered support set with `--input_mode=mixed` and `--input_mode=text_only`, saving each run separately. Use `embed_glm.py` for GLM. The paper uses 2,736 MathVision examples outside the Mini split. The support data are not included. Inspect the paths and layer counts in the individual cells of `diff_embeds_image_vs_no_image.py` before running them. The default `scripts/embed.sh` uses Gaussian noise for a separate experiment.
