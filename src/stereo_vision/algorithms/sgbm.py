from dataclasses import dataclass

import cv2
import numpy as np

from stereo_vision.data.calib import compute_num_disparities


SGBM_MODES: dict[str, int] = {
    "sgbm": cv2.STEREO_SGBM_MODE_SGBM,
    "hh": cv2.STEREO_SGBM_MODE_HH,
    "sgbm_3way": cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    "hh4": cv2.STEREO_SGBM_MODE_HH4,
}


@dataclass(frozen=True)
class SGBMConfig:
    """Configuration for OpenCV StereoSGBM disparity estimation.

    `min_disparity` and `num_disparities` are specified in full-resolution input
    image pixel units and are scaled internally when `scale < 1.0`.
    """

    min_disparity: int = 0
    num_disparities: int = 224
    block_size: int = 3
    p1_multiplier: int = 8
    p2_multiplier: int = 64
    disp12_max_diff: int = 1
    pre_filter_cap: int = 63
    uniqueness_ratio: int = 10
    speckle_window_size: int = 200
    speckle_range: int = 2
    mode: int = cv2.STEREO_SGBM_MODE_HH4
    scale: float = 0.5

    def __post_init__(self) -> None:
        if self.num_disparities <= 0 or self.num_disparities % 16 != 0:
            raise ValueError("num_disparities must be a positive multiple of 16")
        if self.block_size < 1 or self.block_size % 2 == 0:
            raise ValueError("block_size must be a positive odd number")
        if self.p1_multiplier <= 0 or self.p2_multiplier <= self.p1_multiplier:
            raise ValueError("Require 0 < p1_multiplier < p2_multiplier")
        if self.pre_filter_cap < 0:
            raise ValueError("pre_filter_cap must be non-negative")
        if self.uniqueness_ratio < 0:
            raise ValueError("uniqueness_ratio must be non-negative")
        if self.speckle_window_size < 0 or self.speckle_range < 0:
            raise ValueError("Speckle parameters must be non-negative")
        if self.mode not in SGBM_MODES.values():
            raise ValueError(f"Unsupported SGBM mode: {self.mode}")
        if self.scale <= 0.0 or self.scale > 1.0:
            raise ValueError("scale must be in (0.0, 1.0]")


def _upsample_disparity(
    disparity: np.ndarray,
    target_hw: tuple[int, int],
    scale: float,
    min_weight: float = 0.5,
) -> np.ndarray:
    """Upsample sparse disparity using normalized valid-pixel bilinear interpolation."""
    height, width = target_hw
    valid = np.isfinite(disparity).astype(np.float32)
    filled = np.where(valid > 0, disparity, 0.0).astype(np.float32)

    numerator = cv2.resize(filled, (width, height), interpolation=cv2.INTER_LINEAR)
    denominator = cv2.resize(valid, (width, height), interpolation=cv2.INTER_LINEAR)

    upsampled = np.full((height, width), np.nan, dtype=np.float32)
    keep = denominator >= min_weight
    upsampled[keep] = (numerator[keep] / denominator[keep]) / scale
    return upsampled


def compute_disparity(
    left: np.ndarray,
    right: np.ndarray,
    min_disparity: int | None = None,
    num_disparities: int | None = None,
    block_size: int | None = None,
    config: SGBMConfig | None = None,
) -> np.ndarray:
    """Compute a floating-point disparity map (in full-resolution pixels) via StereoSGBM."""
    if left.shape != right.shape:
        raise ValueError("Stereo images must have identical dimensions")

    if left.ndim != 3 or left.shape[2] != 3:
        raise ValueError("Input images must be 3-channel BGR images")

    cfg = config if config is not None else SGBMConfig()
    if (
        min_disparity is not None
        or num_disparities is not None
        or block_size is not None
    ):
        cfg = SGBMConfig(
            min_disparity=cfg.min_disparity if min_disparity is None else min_disparity,
            num_disparities=(
                cfg.num_disparities if num_disparities is None else num_disparities
            ),
            block_size=cfg.block_size if block_size is None else block_size,
            p1_multiplier=cfg.p1_multiplier,
            p2_multiplier=cfg.p2_multiplier,
            disp12_max_diff=cfg.disp12_max_diff,
            pre_filter_cap=cfg.pre_filter_cap,
            uniqueness_ratio=cfg.uniqueness_ratio,
            speckle_window_size=cfg.speckle_window_size,
            speckle_range=cfg.speckle_range,
            mode=cfg.mode,
            scale=cfg.scale,
        )

    left_gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    right_gray = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    height, width = left_gray.shape

    if cfg.scale < 1.0:
        scaled_w = max(1, int(round(width * cfg.scale)))
        scaled_h = max(1, int(round(height * cfg.scale)))
        left_in = cv2.resize(left_gray, (scaled_w, scaled_h), interpolation=cv2.INTER_AREA)
        right_in = cv2.resize(right_gray, (scaled_w, scaled_h), interpolation=cv2.INTER_AREA)
        scaled_min = int(round(cfg.min_disparity * cfg.scale))
        scaled_num = compute_num_disparities(cfg.num_disparities, scale=cfg.scale)
    else:
        left_in = left_gray
        right_in = right_gray
        scaled_min = cfg.min_disparity
        scaled_num = cfg.num_disparities

    matcher = cv2.StereoSGBM_create(
        minDisparity=scaled_min,
        numDisparities=scaled_num,
        blockSize=cfg.block_size,
        P1=cfg.p1_multiplier * cfg.block_size**2,
        P2=cfg.p2_multiplier * cfg.block_size**2,
        disp12MaxDiff=cfg.disp12_max_diff,
        preFilterCap=cfg.pre_filter_cap,
        uniquenessRatio=cfg.uniqueness_ratio,
        speckleWindowSize=cfg.speckle_window_size,
        speckleRange=cfg.speckle_range,
        mode=cfg.mode,
    )

    raw_disparity = matcher.compute(left_in, right_in)

    disparity = raw_disparity.astype(np.float32) / 16.0

    # OpenCV uses minDisparity - 1 as its invalid-disparity sentinel.
    invalid = raw_disparity <= (scaled_min - 1) * 16
    disparity[invalid] = np.nan

    if cfg.scale < 1.0:
        return _upsample_disparity(disparity, (height, width), cfg.scale)

    return disparity
