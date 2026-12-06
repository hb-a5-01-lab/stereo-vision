import cv2
import numpy as np


def _validate_inputs(
    predicted: np.ndarray,
    ground_truth: np.ndarray,
    mask: np.ndarray | None = None,
) -> None:
    if predicted.ndim != 2 or ground_truth.ndim != 2:
        raise ValueError("Predicted and ground-truth disparities must be 2D arrays")

    if predicted.shape != ground_truth.shape:
        raise ValueError("Disparity dimensions do not match")

    if mask is not None and (mask.ndim != 2 or mask.shape != ground_truth.shape):
        raise ValueError("Mask dimensions do not match")


def render_error_map(
    predicted: np.ndarray,
    ground_truth: np.ndarray,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Render a colorized absolute disparity error map (0 to 25.5 px range)."""
    _validate_inputs(predicted, ground_truth, mask)

    valid = np.isfinite(predicted) & np.isfinite(ground_truth)

    if mask is not None:
        valid &= mask == 255

    error = np.full(ground_truth.shape, np.nan, dtype=np.float32)
    error[valid] = np.abs(predicted[valid] - ground_truth[valid])

    # Clip large errors to make smaller errors easier to distinguish.
    visualization = np.zeros(ground_truth.shape, dtype=np.uint8)

    visualization[valid] = np.clip(
        error[valid] * 10,
        0,
        255,
    ).astype(np.uint8)

    colored = cv2.applyColorMap(
        visualization,
        cv2.COLORMAP_TURBO,
    )

    colored[~valid] = 0
    return colored


def display_error_map(
    predicted: np.ndarray,
    ground_truth: np.ndarray,
    mask: np.ndarray | None = None,
) -> None:
    colored = render_error_map(predicted, ground_truth, mask)

    cv2.namedWindow("Disparity Error", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Disparity Error", 1000, 700)
    cv2.imshow("Disparity Error", colored)


def render_invalid_map(
    predicted: np.ndarray,
    ground_truth: np.ndarray,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Render a binary map of valid ground-truth pixels with invalid predictions."""
    _validate_inputs(predicted, ground_truth, mask)

    valid_gt = np.isfinite(ground_truth)

    if mask is not None:
        valid_gt &= mask == 255

    invalid = valid_gt & ~np.isfinite(predicted)

    return invalid.astype(np.uint8) * 255


def display_invalid_map(
    predicted: np.ndarray,
    ground_truth: np.ndarray,
    mask: np.ndarray | None = None,
) -> None:
    visualization = render_invalid_map(predicted, ground_truth, mask)

    cv2.namedWindow("Invalid Predictions", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Invalid Predictions", 1000, 700)
    cv2.imshow("Invalid Predictions", visualization)
