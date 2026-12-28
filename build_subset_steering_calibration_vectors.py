# %%
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


DEFAULT_MODELS = [
    "Qwen3-VL-2B-Thinking",
    "Qwen3-VL-4B-Thinking",
    "Qwen3-VL-8B-Thinking",
    "GLM-4.1V-9B-Thinking",
]

DEFAULT_FRACTIONS = [0.5, 0.25, 0.125]


def list_layer_files(root: Path) -> List[Path]:
    files = [p for p in root.iterdir() if re.fullmatch(r"embeds_\d+\.npy", p.name)]
    if not files:
        raise FileNotFoundError(f"No embeds_*.npy found in {root}")
    return sorted(files, key=lambda p: int(re.search(r"(\d+)", p.name).group(1)))


def subset_tag(fraction: float) -> str:
    if np.isclose(fraction, 0.5):
        return "1_2"
    if np.isclose(fraction, 0.25):
        return "1_4"
    if np.isclose(fraction, 0.125):
        return "1_8"
    return str(fraction).replace(".", "_")


def ensure_same_layout(with_files: List[Path], no_image_files: List[Path]) -> None:
    if len(with_files) != len(no_image_files):
        raise ValueError(
            f"Layer count mismatch: with-image={len(with_files)} vs no-image={len(no_image_files)}"
        )
    for a, b in zip(with_files, no_image_files):
        if a.name != b.name:
            raise ValueError(f"Layer file mismatch: {a.name} vs {b.name}")


def build_shared_subsets(
    n_samples: int,
    fractions: List[float],
    seed: int,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    shuffled_indices = rng.permutation(n_samples)

    subsets: Dict[str, np.ndarray] = {}
    for fraction in fractions:
        k = max(1, int(round(n_samples * fraction)))
        tag = subset_tag(fraction)
        subsets[tag] = np.sort(shuffled_indices[:k].copy())
    return shuffled_indices, subsets


def compute_vectors_for_subset(
    with_files: List[Path],
    no_image_files: List[Path],
    indices: np.ndarray,
    direction: str,
    normalize_steering: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    steering_vectors = []
    calibration_vectors = []

    for with_path, no_image_path in zip(with_files, no_image_files):
        arr_with = np.load(with_path, mmap_mode="r")
        arr_no_image = np.load(no_image_path, mmap_mode="r")

        if arr_with.shape != arr_no_image.shape:
            raise ValueError(
                f"Shape mismatch at {with_path.name}: {arr_with.shape} vs {arr_no_image.shape}"
            )

        sub_with = np.asarray(arr_with[indices], dtype=np.float32)
        sub_no_image = np.asarray(arr_no_image[indices], dtype=np.float32)

        if direction == "a_minus_b":
            diff = sub_no_image - sub_with
        elif direction == "b_minus_a":
            diff = sub_with - sub_no_image
        else:
            raise ValueError(f"Unsupported direction: {direction}")

        steering_vec = diff.mean(axis=0).astype(np.float32)
        if normalize_steering:
            norm = float(np.linalg.norm(steering_vec))
            if norm > 0:
                steering_vec = steering_vec / norm

        calibration_vec = sub_with.mean(axis=0).astype(np.float32)

        steering_vectors.append(steering_vec)
        calibration_vectors.append(calibration_vec)

    steering = np.stack(steering_vectors, axis=0)
    calibration = np.stack(calibration_vectors, axis=0)

    # 对齐当前 runtime:
    # steering: 丢掉 embeds_0
    # calibration: 保留全层
    return steering[1:], calibration


def main(
    base_dir: str = "Data/Representation/MathV_split",
    out_dir: str = "Data/Representation/Subset_ablation_vectors_random",
    models: List[str] = DEFAULT_MODELS,
    fractions: List[float] = DEFAULT_FRACTIONS,
    seed: int = 42,
    direction: str = "a_minus_b",
    normalize_steering: bool = False,
) -> None:
    base_path = Path(base_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    shared_indices = None
    shared_subsets = None
    shared_n = None

    manifest = {
        "base_dir": str(base_path),
        "out_dir": str(out_path),
        "models": models,
        "fractions": fractions,
        "subset_strategy": "random_prefix_after_shuffle",
        "seed": seed,
        "direction": direction,
        "normalize_steering": normalize_steering,
        "subsets": {},
    }

    for model_name in models:
        with_dir = base_path / model_name
        no_image_dir = base_path / f"{model_name}-no-image"

        if not with_dir.exists():
            raise FileNotFoundError(f"Missing with-image directory: {with_dir}")
        if not no_image_dir.exists():
            raise FileNotFoundError(f"Missing no-image directory: {no_image_dir}")

        with_files = list_layer_files(with_dir)
        no_image_files = list_layer_files(no_image_dir)
        ensure_same_layout(with_files, no_image_files)

        n_samples = np.load(with_files[0], mmap_mode="r").shape[0]

        if shared_n is None:
            shared_n = n_samples
            shared_indices, shared_subsets = build_shared_subsets(n_samples, fractions, seed)

            np.save(out_path / "shuffled_indices.npy", shared_indices)
            for tag, idx in shared_subsets.items():
                np.save(out_path / f"indices_{tag}.npy", idx)
                manifest["subsets"][tag] = {
                    "size": int(idx.shape[0]),
                    "fraction": next(f for f in fractions if subset_tag(f) == tag),
                    "indices_path": str(out_path / f"indices_{tag}.npy"),
                }
        elif n_samples != shared_n:
            raise ValueError(
                f"Sample count mismatch for {model_name}: expected {shared_n}, got {n_samples}"
            )

        print(f"[info] Processing model: {model_name}")

        for fraction in fractions:
            tag = subset_tag(fraction)
            indices = shared_subsets[tag]

            steering, calibration = compute_vectors_for_subset(
                with_files=with_files,
                no_image_files=no_image_files,
                indices=indices,
                direction=direction,
                normalize_steering=normalize_steering,
            )

            steering_path = out_path / f"{model_name}_steering_vectors_image_vs_no_image_{tag}.npy"
            calibration_path = out_path / f"{model_name}_calibration_vectors_{tag}.npy"

            np.save(steering_path, steering)
            np.save(calibration_path, calibration)

            print(
                f"[info] saved {model_name} {tag}: "
                f"steering {tuple(steering.shape)} -> {steering_path.name}, "
                f"calibration {tuple(calibration.shape)} -> {calibration_path.name}"
            )

    with (out_path / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"[info] wrote manifest to: {out_path / 'manifest.json'}")


# %%
main(
    base_dir="Data/Representation/MathV_split",
    out_dir="Data/Representation/Subset_ablation_vectors_random",
    models=[
        "Qwen3-VL-2B-Thinking",
        "Qwen3-VL-4B-Thinking",
        "Qwen3-VL-8B-Thinking",
        "GLM-4.1V-9B-Thinking",
    ],
    fractions=[0.5, 0.25, 0.125],
    seed=42,
    direction="a_minus_b",
    normalize_steering=False,
)



