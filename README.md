<h1 align="center">VAST: Reducing Overthinking via Visual Alignment Steering in Large Vision–Language Models</h1>

<p align="center">Anonymous ACL submission<br>
<a href="docs/VAST.pdf">[Paper PDF]</a> &nbsp; <a href="#usage">[Usage]</a></p>

When asked to count squares in a grid, a vision–language model may repeatedly claim that it cannot see the grid, even when the image is present. We find that this behavior can be reduced by steering the model’s hidden states during generation.

<a href="docs/figure1.png"><img src="docs/figure1.png" width="100%" alt="Figure 1. A model guesses the grid layout, hidden states separate by image availability, and VAST reduces reasoning tokens and latency on MathVision Mini."></a>

**Figure 1.** On MathVision Mini, VAST reduces the average reasoning length of Qwen3-VL-4B-Thinking from 11,849 to 8,175 tokens and latency from 9.85 to 6.63 seconds. Pass@1 changes from 54.93% to 54.28%.

## How do hidden states change when the image is removed?

We run each question twice, with and without its image. The t-SNE plots below show the hidden states at layer 25. Each point represents one input, and stars mark the group means.

<p align="center">
<a href="docs/tsne-2b.png"><img src="docs/tsne-2b.png" width="24%" alt="Qwen3-VL-2B, layer 25"></a>
<a href="docs/tsne-4b.png"><img src="docs/tsne-4b.png" width="24%" alt="Qwen3-VL-4B, layer 25"></a>
<a href="docs/tsne-8b.png"><img src="docs/tsne-8b.png" width="24%" alt="Qwen3-VL-8B, layer 25"></a>
<a href="docs/tsne-glm.png"><img src="docs/tsne-glm.png" width="24%" alt="GLM-4.1V-9B, layer 25"></a>
</p>

**t-SNE projections.** Inputs with images (orange) and without images (blue) form distinct clusters in the three Qwen3-VL models. The two groups overlap more in GLM-4.1V-9B.

## Visual Alignment Steering (VAST)

For each selected decoder layer, we average the change in hidden states when we remove the image. This gives us a direction associated with image absence. We estimate it once per model using 2,736 MathVision examples outside the Mini split.

<a href="docs/method.png"><img src="docs/method.png" width="100%" alt="VAST estimates a direction from paired inputs and applies a projection-based correction at inference time."></a>

**Figure 2.** During generation, we center each hidden state on the image-present mean. If the centered state projects positively onto the image-absence direction, VAST reduces that component. This requires no additional training.

## Results

VAST reduces the mean number of reasoning tokens in all 28 comparisons. Pass@1 increases in 22 cases, stays unchanged in four, and decreases in two.

Each cell shows the change in **reasoning tokens (%) / Pass@1 (percentage points)** relative to the original model. All models use the Thinking variant.

| Benchmark | Qwen3-VL-2B | Qwen3-VL-4B | Qwen3-VL-8B | GLM-4.1V-9B |
|:---|---:|---:|---:|---:|
| MathVision Mini | −20.27% / +5.59 | −31.01% / −0.65 | −36.34% / +0.99 | −9.97% / +0.98 |
| OlympiadBench | −14.03% / +7.15 | −4.85% / +1.79 | −16.27% / +3.57 | −8.34% / 0.00 |
| MMMU Val | −13.07% / 0.00 | −30.13% / +1.33 | −29.50% / +1.00 | −10.12% / −0.56 |
| M³CoT | −20.69% / +2.35 | −49.93% / +1.80 | −38.21% / 0.00 | −12.18% / +0.90 |
| RealWorldQA | −16.32% / +3.66 | −34.01% / +1.44 | −36.89% / +1.31 | −19.50% / +0.65 |
| V*Bench | −30.37% / +4.19 | −36.29% / +0.52 | −36.62% / +3.66 | −11.93% / 0.00 |
| AI2D | −18.75% / +0.58 | −56.09% / +1.53 | −36.84% / +0.16 | −8.60% / +0.91 |

See [Tables 1 and 2 in the paper](docs/VAST.pdf) for absolute scores and comparisons with prompting, logit penalties, and SEAL.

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
