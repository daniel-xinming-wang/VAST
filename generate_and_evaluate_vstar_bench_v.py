import fire

from generate_and_evaluate_mmmu_v import generate_and_evaluate as generate_and_evaluate_mmmu


def generate_and_evaluate(
    model_path="Qwen/Qwen3-VL-8B-Thinking",
    dataname="vstar-bench",
    data_path="./exports/vstar_bench_test/vstar-bench.jsonl",
    base_save_path="",
    generation_save_path="",
    overall_trend_save_path="",
    batch_size=64,
    vote_num=1,
    tensor_parallel_size=1,
    max_tokens=40960,
    steering_vector_path="Empty",
    steering_strength=0.0,
    adaptive_steering=False,
    adaptive_alpha=0.1,
    adaptive_reduce="last",
    adaptive_eps=1e-6,
    calibration_vector_path="",
    images_root="./exports/vstar_bench_test",
    outputs_dir="",
    run_name="Qwen3VL_vstar_bench",
    enforce_eager=False,
    prompt_baseline=False,
    prompt_baseline_text=(
        "You are given a clear image. Analyze it directly without questioning image availability."
    ),
    logit_penalty=False,
    logit_penalty_strength=0.0,
    logit_penalty_max_len=-1,
):
    return generate_and_evaluate_mmmu(
        model_path=model_path,
        dataname=dataname,
        data_path=data_path,
        base_save_path=base_save_path,
        generation_save_path=generation_save_path,
        overall_trend_save_path=overall_trend_save_path,
        batch_size=batch_size,
        vote_num=vote_num,
        tensor_parallel_size=tensor_parallel_size,
        max_tokens=max_tokens,
        steering_vector_path=steering_vector_path,
        steering_strength=steering_strength,
        adaptive_steering=adaptive_steering,
        adaptive_alpha=adaptive_alpha,
        adaptive_reduce=adaptive_reduce,
        adaptive_eps=adaptive_eps,
        calibration_vector_path=calibration_vector_path,
        images_root=images_root,
        outputs_dir=outputs_dir,
        run_name=run_name,
        enforce_eager=enforce_eager,
        prompt_baseline=prompt_baseline,
        prompt_baseline_text=prompt_baseline_text,
        logit_penalty=logit_penalty,
        logit_penalty_strength=logit_penalty_strength,
        logit_penalty_max_len=logit_penalty_max_len,
    )


if __name__ == "__main__":
    fire.Fire(generate_and_evaluate)
