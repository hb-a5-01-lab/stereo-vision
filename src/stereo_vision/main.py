import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from stereo_vision.algorithms.sgbm import SGBM_MODES, SGBMConfig, compute_disparity
from stereo_vision.data.calib import compute_num_disparities
from stereo_vision.data.scene import load_scene
from stereo_vision.evaluation.metrics import evaluate_disparity
from stereo_vision.visualization.display import (
    display_disparity,
    display_scene,
    render_disparity,
)
from stereo_vision.visualization.error_map import (
    display_error_map,
    display_invalid_map,
    render_error_map,
    render_invalid_map,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stereo vision pipeline")

    parser.add_argument("input_dir", type=Path)
    parser.add_argument("--ground-truth", type=Path)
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
        "--min-disparity",
        type=int,
        default=0,
        help="Minimum disparity in full-res pixels (default: 0)",
    )
    parser.add_argument(
        "--num-disparities",
        type=int,
        default=None,
        help="Disparity range (multiple of 16); defaults to calib.txt ndisp",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=3,
        help="SGBM matching block size (odd >= 1, default: 3)",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        help="Optional directory to save visualization PNGs",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Skip opening OpenCV GUI windows",
    )

    args = parser.parse_args()

    scene = load_scene(args.input_dir, args.ground_truth)
    calib = scene.calibration_data

    num_disparities = (
        args.num_disparities
        if args.num_disparities is not None
        else compute_num_disparities(calib.ndisp)
    )

    config = SGBMConfig(
        min_disparity=args.min_disparity,
        num_disparities=num_disparities,
        block_size=args.block_size,
        mode=SGBM_MODES[args.mode],
        scale=args.scale,
    )

    print(f"Image dimensions: {scene.left.shape[1]}x{scene.left.shape[0]}")
    print(f"Image dtype: {scene.left.dtype}")
    print(f"Ground truth available: {scene.disparity_gt is not None}")
    if calib is not None:
        print(
            f"Calibration: ndisp={calib.ndisp}, baseline={calib.baseline}, "
            f"doffs={calib.doffs}"
        )
    print(
        f"SGBM config: mode={args.mode}, scale={config.scale}, "
        f"min_disp={config.min_disparity}, num_disp={config.num_disparities}, "
        f"block_size={config.block_size}, P1_mult={config.p1_multiplier}, "
        f"P2_mult={config.p2_multiplier}, pfc={config.pre_filter_cap}, "
        f"ur={config.uniqueness_ratio}, sws={config.speckle_window_size}"
    )

    # Compute disparity.
    start_time = time.perf_counter()

    disparity = compute_disparity(
        scene.left,
        scene.right,
        config=config,
    )

    elapsed_time = time.perf_counter() - start_time

    finite = np.isfinite(disparity)

    print("\n--- SGBM Results ---")
    print(f"Disparity shape: {disparity.shape}")
    print(f"Disparity dtype: {disparity.dtype}")
    print(f"Finite pixels: {np.count_nonzero(finite)}")

    if finite.any():
        valid_disparity = disparity[finite]

        print(
            f"Disparity range: "
            f"{valid_disparity.min():.3f} to "
            f"{valid_disparity.max():.3f}"
        )

    print(f"Processing time: {elapsed_time * 1000:.2f} ms")

    # Ground-truth diagnostics.
    if scene.disparity_gt is not None:
        gt = scene.disparity_gt
        finite_gt = np.isfinite(gt)

        print("\n--- Ground Truth ---")
        print(f"GT shape: {gt.shape}")
        print(f"GT dtype: {gt.dtype}")
        print(f"Finite pixels: {np.count_nonzero(finite_gt)}")
        print(f"NaN pixels: {np.isnan(gt).sum()}")
        print(f"Inf pixels: {np.isinf(gt).sum()}")

        if finite_gt.any():
            valid_gt = gt[finite_gt]

            print(
                f"GT disparity range: "
                f"{valid_gt.min():.3f} to "
                f"{valid_gt.max():.3f}"
            )
            print(f"GT disparity mean: {valid_gt.mean():.3f}")

    # Evaluation.
    if scene.disparity_gt is not None:
        metrics = evaluate_disparity(
            predicted=disparity,
            ground_truth=scene.disparity_gt,
            mask=scene.mask,
        )

        print("\n--- Evaluation Results ---")
        print(f"MAE: {metrics['mae']:.4f} px")
        print(f"RMSE: {metrics['rmse']:.4f} px")
        print(f"Bad 1.0: {metrics['bad_1']:.2f}%")
        print(f"Bad 2.0: {metrics['bad_2']:.2f}%")
        print(f"Coverage: {metrics['coverage']:.2f}%")
        print(f"Valid GT pixels: {metrics['valid_pixels']}")
        print(f"Predicted pixels: {metrics['predicted_pixels']}")
        print(f"Invalid predictions: {metrics['invalid_predictions']}")

    # Ground-truth mask diagnostics.
    if scene.mask is not None:
        print("\n--- Ground Truth Mask ---")
        print(f"Mask shape: {scene.mask.shape}")
        print(f"Mask dtype: {scene.mask.dtype}")
        print(f"Mask values: {np.unique(scene.mask)}")
        print(f"Nonzero pixels: {np.count_nonzero(scene.mask)}")

        if scene.disparity_gt is not None:
            valid = (scene.mask == 255) & np.isfinite(scene.disparity_gt)
            print(f"Valid non-occluded pixels: {np.count_nonzero(valid)}")

    if args.save_dir is not None:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(
            str(args.save_dir / "sgbm_disparity.png"),
            render_disparity(disparity),
        )
        if scene.disparity_gt is not None:
            cv2.imwrite(
                str(args.save_dir / "gt_disparity.png"),
                render_disparity(scene.disparity_gt, mask=scene.mask),
            )
            cv2.imwrite(
                str(args.save_dir / "error_map.png"),
                render_error_map(
                    predicted=disparity,
                    ground_truth=scene.disparity_gt,
                    mask=scene.mask,
                ),
            )
            cv2.imwrite(
                str(args.save_dir / "invalid_map.png"),
                render_invalid_map(
                    predicted=disparity,
                    ground_truth=scene.disparity_gt,
                    mask=scene.mask,
                ),
            )

    if not args.no_display:
        # Display results.
        display_scene(scene)

        display_disparity(
            disparity,
            window_name="SGBM Disparity",
        )

        if scene.disparity_gt is not None:
            display_error_map(
                predicted=disparity,
                ground_truth=scene.disparity_gt,
                mask=scene.mask,
            )

            display_invalid_map(
                predicted=disparity,
                ground_truth=scene.disparity_gt,
                mask=scene.mask,
            )

        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
