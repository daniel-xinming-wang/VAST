from typing import Any, Dict, List, Optional
from string import ascii_uppercase
from PIL import Image
from transformers import AutoProcessor, AutoConfig
from datasets import load_dataset
from jinja2 import Template
import json
import fire
import os
import re
import inspect
import time
from tqdm import tqdm
from utils import (
    TIP_DISCLAIMER_BASE_PHRASES,
    build_prefix_aware_penalty_extra_args,
    get_prefix_aware_logits_processor_class,
)

_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_ANSWER_RE = re.compile(r"ANSWER\s*:\s*(.+)$", re.IGNORECASE | re.MULTILINE)
_TRAILING_PUNCT_RE = re.compile(r"^[\s:：\-–—]*|[\s\.\,\!\?\;\:：\"'`]+$")

_NUMBER_WORDS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
}


def extract_boxed_content(text: str) -> str:
    if not isinstance(text, str) or "\\boxed{" not in text:
        return "None"
    try:
        matches = _BOXED_RE.findall(text)
        if matches:
            return matches[-1].strip()
    except Exception:
        pass
    try:
        start = text.rfind("\\boxed{")
        if start == -1:
            return "None"
        i = start + len("\\boxed{")
        depth = 1
        j = i
        while j < len(text):
            ch = text[j]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[i:j].strip()
            j += 1
    except Exception:
        pass
    return "None"


def clean_short_answer(text: Optional[str]) -> str:
    if text is None:
        return ""
    out = str(text).strip()
    out = out.replace("</answer>", " ").replace("</s>", " ").replace("<|im_end|>", " ")
    out = out.replace("<|end_of_box|>", " ")
    out = re.sub(r"\s+", " ", out).strip()
    out = _TRAILING_PUNCT_RE.sub("", out)
    return out.strip()


def normalize_answer(value: Optional[str]) -> str:
    text = clean_short_answer(value).lower()
    if not text:
        return ""
    text = text.replace("towards", "toward")
    text = text.replace("opposition", "opposite")
    text = _NUMBER_WORDS.get(text, text)
    return text


def expected_choice_letters(question: str) -> List[str]:
    matches = re.findall(r"\b([A-F])\.\s", question or "")
    ordered: List[str] = []
    for match in matches:
        if match not in ordered:
            ordered.append(match)
    return ordered


def extract_choice_letter(text: str, question: str) -> Optional[str]:
    if not isinstance(text, str):
        return None
    letters = expected_choice_letters(question)
    if not letters:
        return None
    for pattern in [
        r"ANSWER\s*:\s*([A-F])\b",
        r"(?:final answer|correct answer is|answer is|answer)\s*[:：]?\s*([A-F])\b",
        r"^\s*([A-F])\s*$",
    ]:
        matches = re.findall(pattern, text, re.IGNORECASE | re.MULTILINE)
        for candidate in reversed(matches):
            cand = candidate.upper()
            if cand in letters:
                return cand
    matches = re.findall(r"\b([A-F])\b", text, re.IGNORECASE)
    for candidate in reversed(matches):
        cand = candidate.upper()
        if cand in letters:
            return cand
    return None


def extract_final_answer(text: str, question: str) -> str:
    boxed = extract_boxed_content(text)
    if boxed != "None":
        return clean_short_answer(boxed)

    answer_matches = _ANSWER_RE.findall(text or "")
    for candidate in reversed(answer_matches):
        cleaned = clean_short_answer(candidate)
        if cleaned:
            return cleaned

    letter = extract_choice_letter(text, question)
    if letter:
        return letter

    if isinstance(text, str):
        lines = [clean_short_answer(line) for line in text.splitlines()]
        for line in reversed(lines):
            if line:
                return line

    return "None"


def load_realworldqa_records(
    data_path: str,
    hf_dataset_name: str,
    hf_subset: str,
    hf_split: str,
) -> List[Dict[str, Any]]:
    if data_path and os.path.exists(data_path):
        if data_path.endswith(".jsonl"):
            records: List[Dict[str, Any]] = []
            with open(data_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    records.append(json.loads(line))
            return records
        with open(data_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, list):
            return payload
        raise ValueError(f"Unsupported JSON structure in {data_path}. Expected a list of records.")

    subset = None if hf_subset in ("", "default", None) else hf_subset
    dataset = load_dataset(hf_dataset_name, subset, split=hf_split)
    return [dict(row) for row in dataset]


def pil_image_from_record(record: Dict[str, Any], images_root: str, data_path: str = "") -> Optional[Image.Image]:
    image_rel = record.get("image_1")
    if isinstance(image_rel, str) and image_rel:
        candidates: List[str] = []
        if os.path.isabs(image_rel):
            candidates.append(image_rel)
        if images_root:
            candidates.append(os.path.join(images_root, image_rel))
            candidates.append(os.path.join(images_root, os.path.basename(image_rel)))
        if data_path:
            data_dir = os.path.dirname(data_path)
            if data_dir:
                candidates.append(os.path.join(data_dir, image_rel))
                candidates.append(os.path.join(data_dir, os.path.basename(image_rel)))
        for candidate in candidates:
            if os.path.exists(candidate):
                return Image.open(candidate).convert("RGB")

    image_obj = record.get("image")
    if isinstance(image_obj, Image.Image):
        return image_obj.convert("RGB")
    if isinstance(image_obj, dict):
        candidate = image_obj.get("path")
        if candidate and os.path.exists(candidate):
            return Image.open(candidate).convert("RGB")

    image_path = record.get("image_path")
    if isinstance(image_path, str) and image_path:
        candidates: List[str] = []
        if os.path.isabs(image_path):
            candidates.append(image_path)
        if images_root:
            candidates.append(os.path.join(images_root, image_path))
            candidates.append(os.path.join(images_root, os.path.basename(image_path)))
        for candidate in candidates:
            if os.path.exists(candidate):
                return Image.open(candidate).convert("RGB")
    return None


def generate_and_evaluate(
    model_path="Qwen/Qwen3-VL-8B-Thinking",
    dataname="RealWorldQA",
    data_path="./Data/exports/realworldqa_test/RealWorldQA.jsonl",
    hf_dataset_name="lmms-lab/RealWorldQA",
    hf_subset="default",
    hf_split="test",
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
    images_root="./Data/exports/realworldqa_test",
    outputs_dir="",
    run_name="Qwen3VL_RealWorldQA",
    enforce_eager=False,
    prompt_baseline=False,
    prompt_baseline_text=(
        "You are given a clear image. Analyze it directly without questioning image availability."
    ),
    logit_penalty=False,
    logit_penalty_strength=0.0,
    logit_penalty_max_len=-1,
):
    from vllm import LLM, SamplingParams, ModelRegistry

    if base_save_path and not os.path.exists(base_save_path):
        os.makedirs(base_save_path, exist_ok=True)

    if steering_vector_path in (None, "", "Empty"):
        print("[info] No steering vector path provided; steering disabled.")
    path_provided = steering_vector_path not in (None, "", "Empty")
    path_exists = os.path.exists(steering_vector_path) if path_provided else False
    strength_nonzero = float(steering_strength) != 0.0 if steering_strength is not None else False
    if path_provided and not path_exists:
        print(f"[warn] Steering vector path not found: {steering_vector_path}. Disabling steering.")
    if path_provided and not strength_nonzero and not adaptive_steering:
        print("[info] Steering strength is 0.0; steering disabled.")
    if path_provided and adaptive_steering and float(adaptive_alpha) == 0.0:
        print("[warn] adaptive_alpha is 0.0; adaptive steering will be a no-op.")

    steering_enabled = path_provided and path_exists and (strength_nonzero or adaptive_steering)
    if steering_enabled:
        if "Qwen" in model_path:
            ModelRegistry.register_model(
                "Qwen3VLForConditionalGeneration",
                "steer_qwen3_vl_vllm:SteerQwen3VLForConditionalGeneration",
            )
            print("Registered SteerQwen3VLForConditionalGeneration for vLLM.")
        else:
            ModelRegistry.register_model(
                "Glm4vForConditionalGeneration",
                "steer_glm4_1v_vllm:SteerGlm4vForConditionalGeneration",
            )
            print("Registered SteerGlm4vForConditionalGeneration for vLLM.")
    else:
        os.environ.pop("steering_vector_path", None)
        os.environ.pop("steering_strength_list", None)

    available_params = set(inspect.signature(SamplingParams).parameters)
    sampling_args = {
        "temperature": 0.8,
        "top_p": 0.95,
        "top_k": 20,
        "repetition_penalty": 1.1,
        "presence_penalty": 0.0,
        "max_tokens": max_tokens,
        "n": vote_num,
        "stop": [
            "<|im_end|>",
            "</answer>",
            "<|end_of_box|>",
            "</s>",
            "<|endoftext|>",
            "<|end_of_text|>",
            "<|eot_id|>",
        ],
    }
    sampling_args = {k: v for k, v in sampling_args.items() if k in available_params}
    sampling_params = SamplingParams(**sampling_args)

    processor = AutoProcessor.from_pretrained(model_path)
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    if not getattr(processor, "apply_chat_template", None):
        raise RuntimeError("Loaded processor does not support apply_chat_template.")
    if not getattr(processor, "chat_template", None) and getattr(tokenizer, "chat_template", None):
        processor.chat_template = tokenizer.chat_template

    logit_penalty_enabled = bool(logit_penalty) and float(logit_penalty_strength) > 0.0
    penalty_processor_cls = None
    if logit_penalty_enabled:
        extra_args, penalty_token_ids, penalty_token_debug, penalty_phrases = build_prefix_aware_penalty_extra_args(
            tokenizer=tokenizer,
            penalty_strength=logit_penalty_strength,
            max_len=logit_penalty_max_len,
            base_phrases=TIP_DISCLAIMER_BASE_PHRASES,
        )
        if extra_args is not None and "extra_args" in available_params:
            sampling_args["extra_args"] = extra_args
            sampling_args = {k: v for k, v in sampling_args.items() if k in available_params}
            sampling_params = SamplingParams(**sampling_args)
            penalty_processor_cls = get_prefix_aware_logits_processor_class()
            print(
                f"[info] Logit penalty enabled: strength={logit_penalty_strength}, "
                f"max_len={logit_penalty_max_len}, token_count={len(penalty_token_ids)}"
            )
            for phrase, encoded in penalty_token_debug:
                print(f"[info] penalty phrase '{phrase}' -> token_ids={encoded}")
        else:
            print("[warn] extra_args not available; logit penalty disabled.")
            logit_penalty_enabled = False
            penalty_token_ids, penalty_phrases = [], []
    else:
        penalty_token_ids, penalty_phrases = [], []

    template_jinja = """\
    This is the problem:
    {{prompt}}
    {{options_block}}
    """
    prompt_template = Template(template_jinja)

    def create_llm(
        steering_strength_value: float,
        steering_vector_path_value: str,
        model_path_value: str,
        tensor_parallel_size_value: int = 1,
    ):
        os.environ.pop("steering_strength", None)
        os.environ.pop("steering_strength_list", None)
        os.environ.pop("steering_vector_path", None)
        os.environ.pop("steering_adaptive", None)
        os.environ.pop("steering_adaptive_config", None)
        os.environ.pop("steering_adaptive_alpha", None)
        os.environ.pop("steering_calibration_path", None)

        if steering_enabled:
            config = AutoConfig.from_pretrained(model_path_value)
            num_layers = getattr(
                getattr(config, "text_config", config),
                "num_hidden_layers",
                getattr(config, "num_hidden_layers", 1),
            )
            print(f"Model has {num_layers} layers.")
            base_strength = 1.0 if adaptive_steering else steering_strength_value
            steering_strength_list = [0.0] * int(num_layers)
            for idx in (7, 8, 9, 10, 11):
                if idx < len(steering_strength_list):
                    steering_strength_list[idx] = base_strength
            print(f"Set steering_strength_list to: {steering_strength_list}")
            os.environ["steering_strength_list"] = ",".join(map(str, steering_strength_list))
            os.environ["steering_vector_path"] = steering_vector_path_value
            print(f"Set steering_vector_path to: {steering_vector_path_value}")
            if calibration_vector_path:
                if os.path.exists(calibration_vector_path):
                    os.environ["steering_calibration_path"] = calibration_vector_path
                    print(f"Set steering_calibration_path to: {calibration_vector_path}")
                else:
                    print(f"[warn] calibration_vector_path not found: {calibration_vector_path}")
            if adaptive_steering:
                os.environ["steering_adaptive_alpha"] = str(adaptive_alpha)
                adaptive_cfg = {"reduce": adaptive_reduce, "eps": adaptive_eps}
                os.environ["steering_adaptive"] = "1"
                os.environ["steering_adaptive_config"] = json.dumps(adaptive_cfg)

        llm_kwargs = dict(
            model=model_path_value,
            tensor_parallel_size=tensor_parallel_size_value,
            dtype="bfloat16",
            max_model_len=max_tokens,
            gpu_memory_utilization=0.9,
            limit_mm_per_prompt={"image": 4},
            enforce_eager=enforce_eager,
        )
        if penalty_processor_cls is not None:
            llm_kwargs["logits_processors"] = [penalty_processor_cls]
        return LLM(**llm_kwargs)

    llm = create_llm(steering_strength, steering_vector_path, model_path, tensor_parallel_size)

    question_dataset = load_realworldqa_records(
        data_path=data_path,
        hf_dataset_name=hf_dataset_name,
        hf_subset=hf_subset,
        hf_split=hf_split,
    )
    print(f"Preprocessing {len(question_dataset)} datapoints")

    processed_prompts: List[str] = []
    images_batch: List[Optional[List[Image.Image]]] = []
    original_data: List[Dict[str, Any]] = []

    for idx, datapoint in enumerate(tqdm(question_dataset)):
        question = datapoint.get("question", "")
        pil_image = pil_image_from_record(datapoint, images_root, data_path=data_path)
        if pil_image is None:
            raise RuntimeError(
                f"Failed to load image for sample {idx}. "
                "Provide images_root for local exports, or leave data_path empty to load from Hugging Face."
            )

        options_block = ""
        system_content = "Please reason step by step, and put your final answer within \\boxed{}."
        if prompt_baseline:
            system_content = f"{prompt_baseline_text}\n\n{system_content}"

        prompt_temp = prompt_template.render(prompt=question, options_block=options_block)

        messages = [
            {"role": "system", "content": system_content},
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": prompt_temp}],
            },
        ]
        prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        processed_prompts.append(prompt_text)
        images_batch.append([pil_image])

        record = dict(datapoint)
        record["question_id"] = record.get("question_id") or record.get("id") or f"idx_{idx}"
        original_data.append(record)

    structured_inputs = [
        {"prompt": prompt, "multi_modal_data": {"image": images}}
        for prompt, images in zip(processed_prompts, images_batch)
    ]

    all_generated_texts: List[List[str]] = []
    total = len(structured_inputs)
    generation_start = time.perf_counter()
    for start in range(0, total, batch_size):
        batch = structured_inputs[start:start + batch_size]
        outputs = llm.generate(prompts=batch, sampling_params=sampling_params)
        for req_out in outputs:
            texts = [o.text for o in req_out.outputs]
            all_generated_texts.append(texts)
        done = min(start + batch_size, total)
        if done % max(10, batch_size) == 0 or done == total:
            print(f"Processed {done}/{total} samples (batched)")
    generation_seconds = time.perf_counter() - generation_start

    results_for_saving = []
    total_output_tokens = 0
    for i, generations in enumerate(all_generated_texts):
        datapoint = original_data[i]
        question = datapoint.get("question", "")
        gt = datapoint.get("answer")
        gt_norm = normalize_answer(gt)

        one_record = dict(datapoint)
        one_record["llm_reasoning"] = []
        one_record["llm_answer"] = []
        one_record["llm_final_answer"] = []
        one_record["is_correct"] = []
        one_record["llm_reasoning_token_num"] = []
        one_record["llm_answer_token_num"] = []

        for rollout in generations:
            think_idx = rollout.find("</think>")
            if think_idx != -1:
                llm_reasoning = rollout[:think_idx]
                llm_answer = rollout[think_idx + len("</think>"):].strip()
            else:
                llm_reasoning = rollout
                llm_answer = rollout.strip()

            final_answer = extract_final_answer(rollout, question)
            if final_answer == "None":
                final_answer = extract_final_answer(llm_answer, question)
            final_norm = normalize_answer(final_answer)
            is_correct = bool(final_norm and final_norm == gt_norm)

            reasoning_tok = len(tokenizer.encode(llm_reasoning))
            answer_tok = len(tokenizer.encode(llm_answer))
            total_output_tokens += reasoning_tok + answer_tok

            one_record["llm_reasoning"].append(llm_reasoning)
            one_record["llm_answer"].append(llm_answer)
            one_record["llm_final_answer"].append(final_answer)
            one_record["is_correct"].append(is_correct)
            one_record["llm_reasoning_token_num"].append(reasoning_tok)
            one_record["llm_answer_token_num"].append(answer_tok)

        def _avg(xs: List[float]) -> float:
            return sum(xs) / len(xs) if xs else 0.0

        one_record["avg_llm_reasoning_token_num"] = _avg(one_record["llm_reasoning_token_num"])
        one_record["avg_llm_answer_token_num"] = _avg(one_record["llm_answer_token_num"])
        one_record["accuracy"] = _avg(one_record["is_correct"])
        results_for_saving.append(one_record)

    if outputs_dir:
        eval_out = os.path.join(outputs_dir, f"{run_name}.jsonl")
        os.makedirs(os.path.dirname(eval_out), exist_ok=True)
        with open(eval_out, "w", encoding="utf-8") as wf:
            for rec in results_for_saving:
                fa_list = rec.get("llm_final_answer", []) or ["None"]
                majority = max(set(fa_list), key=fa_list.count) if fa_list else "None"
                wf.write(
                    json.dumps(
                        {"question_id": rec.get("question_id"), "prediction": majority},
                        ensure_ascii=False,
                    ) + "\n"
                )
        print(f"Wrote evaluator file to: {eval_out}")

    if generation_save_path:
        with open(generation_save_path, "w", encoding="utf-8") as f:
            json.dump(results_for_saving, f, ensure_ascii=False, indent=2)
        print(f"Results saved to {generation_save_path}")

    total_accuracy = (
        sum(datapoint["accuracy"] for datapoint in results_for_saving) / len(results_for_saving)
        if results_for_saving
        else 0.0
    )
    avg_reasoning_tokens = (
        sum(dp.get("avg_llm_reasoning_token_num", 0.0) for dp in results_for_saving) / len(results_for_saving)
        if results_for_saving
        else 0.0
    )
    avg_answer_tokens = (
        sum(dp.get("avg_llm_answer_token_num", 0.0) for dp in results_for_saving) / len(results_for_saving)
        if results_for_saving
        else 0.0
    )
    avg_latency_s = generation_seconds / total if total else 0.0
    output_tokens_per_sec = total_output_tokens / generation_seconds if generation_seconds else 0.0

    print(f"Total accuracy: {total_accuracy}")
    print(f"Average reasoning token num: {avg_reasoning_tokens}")
    print(f"Average answer token num: {avg_answer_tokens}")
    print(f"Average time latency (s): {avg_latency_s}")
    print(f"Output tokens/s: {output_tokens_per_sec}")

    if overall_trend_save_path:
        if os.path.exists(overall_trend_save_path) and os.path.getsize(overall_trend_save_path) > 0:
            with open(overall_trend_save_path, "r", encoding="utf-8") as f:
                overall_trend_data = json.load(f)
        else:
            overall_trend_data = []

        new_entry = {
            "strength": steering_strength,
            "total_accuracy": total_accuracy,
            "average_reasoning_token_num": avg_reasoning_tokens,
            "average_answer_token_num": avg_answer_tokens,
            "average_time_latency_s": avg_latency_s,
            "output_tokens_per_sec": output_tokens_per_sec,
            "alpha": adaptive_alpha,
            "prompt_baseline": bool(prompt_baseline),
            "prompt_baseline_text": prompt_baseline_text if prompt_baseline else "",
            "logit_penalty": bool(logit_penalty_enabled),
            "logit_penalty_strength": float(logit_penalty_strength) if logit_penalty_enabled else 0.0,
            "logit_penalty_max_len": int(logit_penalty_max_len) if logit_penalty_enabled else -1,
            "logit_penalty_phrases": penalty_phrases if logit_penalty_enabled else [],
        }
        existing_entry = next(
            (
                entry
                for entry in overall_trend_data
                if entry.get("strength") == steering_strength
                and entry.get("alpha") == adaptive_alpha
                and bool(entry.get("prompt_baseline", False)) == bool(prompt_baseline)
                and entry.get("prompt_baseline_text", "") == (prompt_baseline_text if prompt_baseline else "")
                and bool(entry.get("logit_penalty", False)) == bool(logit_penalty_enabled)
                and float(entry.get("logit_penalty_strength", 0.0)) == (float(logit_penalty_strength) if logit_penalty_enabled else 0.0)
                and int(entry.get("logit_penalty_max_len", -1)) == (int(logit_penalty_max_len) if logit_penalty_enabled else -1)
            ),
            None,
        )
        if existing_entry:
            existing_entry.update(new_entry)
        else:
            overall_trend_data.append(new_entry)

        with open(overall_trend_save_path, "w", encoding="utf-8") as f:
            json.dump(overall_trend_data, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    fire.Fire(generate_and_evaluate)
