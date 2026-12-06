import numpy as np


def evaluate_disparity(
    predicted: np.ndarray,
    ground_truth: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, float | int]:
    if predicted.ndim != 2 or ground_truth.ndim != 2:
        raise ValueError("Predicted and ground-truth disparities must be 2D arrays")

    if predicted.shape != ground_truth.shape:
        raise ValueError("Predicted and ground-truth dimensions do not match")

    # Pixels with valid, non-occluded ground truth.
    valid_gt = np.isfinite(ground_truth)

    if mask is not None:
        if mask.ndim != 2 or mask.shape != ground_truth.shape:
            raise ValueError("Mask and ground-truth dimensions do not match")

        valid_gt &= mask == 255

    if not valid_gt.any():
        raise ValueError("No valid ground-truth pixels available")

    # Pixels for which SGBM produced a valid prediction.
    valid_pred = np.isfinite(predicted)
    evaluated = valid_gt & valid_pred

    if not evaluated.any():
        raise ValueError("No valid predicted disparities available")

    error = np.abs(predicted[evaluated] - ground_truth[evaluated])

    # Invalid predictions count as failures for bad-pixel metrics.
    total = np.count_nonzero(valid_gt)
    invalid_count = total - np.count_nonzero(evaluated)

    bad_1_count = np.count_nonzero(error > 1.0) + invalid_count
    bad_2_count = np.count_nonzero(error > 2.0) + invalid_count

    return {
        "mae": float(np.mean(error)),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "bad_1": float(bad_1_count / total * 100),
        "bad_2": float(bad_2_count / total * 100),
        "coverage": float(np.count_nonzero(evaluated) / total * 100),
        "valid_pixels": int(total),
        "predicted_pixels": int(np.count_nonzero(evaluated)),
        "invalid_predictions": int(invalid_count),
    }
