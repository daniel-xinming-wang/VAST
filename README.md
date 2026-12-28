# VAST: Reducing Overthinking via Visual Alignment Steering in Large Vision–Language Models

## Usage

Use **vLLM 0.11.1**. Steering and calibration vectors are included in `Data/Representation/`.

Set the model, data paths, and matching vector paths in the benchmark script. For VAST, enable `adaptive_steering`, set a positive `adaptive_alpha`, and disable prompt and logit baselines.

Run the script for your benchmark from the repository root.

```bash
bash scripts/generate_and_evaluate.sh              # MathVision Mini
bash scripts/generate_and_evaluate_olympiad.sh     # OlympiadBench
bash scripts/generate_and_evaluate_mmmu.sh         # MMMU
bash scripts/generate_and_evaluate_m3cot.sh        # M³CoT
bash scripts/generate_and_evaluate_realworldqa.sh  # RealWorldQA
bash scripts/generate_and_evaluate_vstar_bench.sh  # V*Bench
bash scripts/generate_and_evaluate_ai2d.sh         # AI2D
```

MathVision and OlympiadBench also require the external scorer `Assets.MATHVmain.evaluation.utils.is_equal`.
