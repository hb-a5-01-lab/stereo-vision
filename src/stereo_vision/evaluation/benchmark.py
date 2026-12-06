import argparse
import csv
from dataclasses import dataclass, replace
from pathlib import Path
import time

import numpy as np

from stereo_vision.algorithms.sgbm import SGBM_MODES, SGBMConfig, compute_disparity
from stereo_vision.data.calib import compute_num_disparities
from stereo_vision.data.scene import load_scene
from stereo_vision.evaluation.metrics import evaluate_disparity


@dataclass(frozen=True)
class SceneBenchmarkResult:
    """Evaluation metrics and runtime for a single stereo scene."""

    scene: str
    width: int
    height: int
    ndisp: int
    time_ms: float
    mae: float
    rmse: float
    bad_1: float
    bad_2: float
    coverage: float
    valid_pixels: int
    predicted_pixels: int
    invalid_predictions: int


def discover_scenes(
    input_root: Path,
    ground_truth_root: Path,
) -> list[tuple[str, Path, Path]]:
    """Find scenes present in both input and ground-truth directories."""
    input_root = Path(input_root)
    ground_truth_root = Path(ground_truth_root)

    if not input_root.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_root}")
    if not ground_truth_root.is_dir():
        raise FileNotFoundError(
            f"Ground-truth directory not found: {ground_truth_root}"
        )

    scenes: list[tuple[str, Path, Path]] = []
    for entry in sorted(input_root.iterdir()):
        if not entry.is_dir():
            continue
        gt_dir = ground_truth_root / entry.name
        if (gt_dir / "disp0GT.pfm").is_file():
            scenes.append((entry.name, entry, gt_dir))

    if not scenes:
        raise ValueError(
            f"No matching scenes with disp0GT.pfm found under {input_root}"
        )

    return scenes


def run_benchmark(
    input_root: Path,
    ground_truth_root: Path,
    base_config: SGBMConfig | None = None,
) -> list[SceneBenchmarkResult]:
    """Run SGBM across all discovered scenes and return per-scene results."""
    cfg_template = base_config if base_config is not None else SGBMConfig()
    results: list[SceneBenchmarkResult] = []

    for name, in_dir, gt_dir in discover_scenes(input_root, ground_truth_root):
        scene = load_scene(in_dir, gt_dir)
        if scene.disparity_gt is None or scene.calibration_data is None:
            continue

        num_disp = compute_num_disparities(scene.calibration_data.ndisp)
        scene_cfg = replace(cfg_template, num_disparities=num_disp)

        t0 = time.perf_counter()
        predicted = compute_disparity(scene.left, scene.right, config=scene_cfg)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        metrics = evaluate_disparity(
            predicted=predicted,
            ground_truth=scene.disparity_gt,
            mask=scene.mask,
        )

        results.append(
            SceneBenchmarkResult(
                scene=name,
                width=scene.left.shape[1],
                height=scene.left.shape[0],
                ndisp=scene.calibration_data.ndisp,
                time_ms=elapsed_ms,
                mae=float(metrics["mae"]),
                rmse=float(metrics["rmse"]),
                bad_1=float(metrics["bad_1"]),
                bad_2=float(metrics["bad_2"]),
                coverage=float(metrics["coverage"]),
                valid_pixels=int(metrics["valid_pixels"]),
                predicted_pixels=int(metrics["predicted_pixels"]),
                invalid_predictions=int(metrics["invalid_predictions"]),
            )
        )

    return results


def export_csv(results: list[SceneBenchmarkResult], output_path: Path) -> None:
    """Write per-scene benchmark results to CSV."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "scene",
        "width",
        "height",
        "ndisp",
        "time_ms",
        "mae",
        "rmse",
        "bad_1",
        "bad_2",
        "coverage",
        "valid_pixels",
        "predicted_pixels",
        "invalid_predictions",
    ]
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow(row.__dict__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-scene stereo benchmark")
    parser.add_argument(
        "input_root",
        type=Path,
        nargs="?",
        default=Path("datasets/input_data/MiddEval3/trainingF"),
    )
    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=Path("datasets/ground_truth/MiddEval3/trainingF"),
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=0.5,
        help="Input resolution scale factor in (0, 1] (default: 0.5)",
    )
    parser.add_argument(
        "--mode",
        choices=tuple(SGBM_MODES.keys()),
        default="hh4",
        help="OpenCV StereoSGBM mode (default: hh4)",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=3,
        help="SGBM matching block size (default: 3)",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        help="Optional path to export per-scene metrics CSV",
    )

    args = parser.parse_args()
    cfg = SGBMConfig(
        block_size=args.block_size,
        mode=SGBM_MODES[args.mode],
        scale=args.scale,
    )

    results = run_benchmark(args.input_root, args.ground_truth, base_config=cfg)

    print(
        f"{'Scene':14s} | {'Size':9s} | {'ndisp':5s} | {'Time(ms)':8s} | "
        f"{'MAE':6s} | {'RMSE':6s} | {'Bad1':6s} | {'Bad2':6s} | {'Cov':6s}"
    )
    print("-" * 86)
    for r in results:
        print(
            f"{r.scene:14s} | {r.width}x{r.height} | {r.ndisp:5d} | {r.time_ms:8.1f} | "
            f"{r.mae:6.3f} | {r.rmse:6.3f} | {r.bad_1:5.2f}% | {r.bad_2:5.2f}% | "
            f"{r.coverage:5.2f}%"
        )

    print("-" * 86)
    print(
        f"{'MEAN':14s} | {'':9s} | {'':5s} | "
        f"{np.mean([r.time_ms for r in results]):8.1f} | "
        f"{np.mean([r.mae for r in results]):6.3f} | "
        f"{np.mean([r.rmse for r in results]):6.3f} | "
        f"{np.mean([r.bad_1 for r in results]):5.2f}% | "
        f"{np.mean([r.bad_2 for r in results]):5.2f}% | "
        f"{np.mean([r.coverage for r in results]):5.2f}%"
    )

    if args.csv is not None:
        export_csv(results, args.csv)
        print(f"\nExported CSV to {args.csv}")


if __name__ == "__main__":
    main()
