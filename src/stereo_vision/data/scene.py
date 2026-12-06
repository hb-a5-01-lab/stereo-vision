from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .calib import StereoCalibration, parse_calibration
from .pfm import read_pfm


@dataclass
class StereoScene:
    left: np.ndarray
    right: np.ndarray
    calibration: str
    disparity_gt: np.ndarray | None = None
    mask: np.ndarray | None = None
    calibration_data: StereoCalibration | None = None


def load_scene(
    input_dir: Path,
    ground_truth_dir: Path | None = None,
) -> StereoScene:
    input_dir = Path(input_dir)

    left_path = input_dir / "im0.png"
    right_path = input_dir / "im1.png"
    calib_path = input_dir / "calib.txt"

    for path in (left_path, right_path, calib_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing file: {path}")

    left = cv2.imread(str(left_path), cv2.IMREAD_COLOR)
    right = cv2.imread(str(right_path), cv2.IMREAD_COLOR)

    if left is None or right is None:
        raise RuntimeError("Failed to load images")

    if left.shape != right.shape:
        raise ValueError("Stereo images have different dimensions")

    calibration = calib_path.read_text()
    calibration_data = parse_calibration(calibration)

    if (calibration_data.width, calibration_data.height) != (
        left.shape[1],
        left.shape[0],
    ):
        raise ValueError(
            "Calibration dimensions do not match input image dimensions"
        )

    disparity_gt = None
    mask = None

    if ground_truth_dir is not None:
        ground_truth_dir = Path(ground_truth_dir)

        disparity_path = ground_truth_dir / "disp0GT.pfm"
        mask_path = ground_truth_dir / "mask0nocc.png"

        if disparity_path.is_file():
            disparity_gt, _ = read_pfm(disparity_path)

            if disparity_gt.shape != left.shape[:2]:
                raise ValueError(
                    "Ground-truth disparity dimensions do not match input images"
                )

        if mask_path.is_file():
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

            if mask is None:
                raise RuntimeError("Failed to load ground-truth mask")

            if mask.shape != left.shape[:2]:
                raise ValueError(
                    "Ground-truth mask dimensions do not match input images"
                )

    return StereoScene(
        left=left,
        right=right,
        calibration=calibration,
        disparity_gt=disparity_gt,
        mask=mask,
        calibration_data=calibration_data,
    )
