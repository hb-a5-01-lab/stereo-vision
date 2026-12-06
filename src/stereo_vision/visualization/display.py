import cv2
import numpy as np

from ..data.scene import StereoScene


def render_disparity(
    disparity: np.ndarray,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Render a colorized disparity map with invalid pixels masked to black."""
    if disparity.ndim != 2:
        raise ValueError("Disparity must be a 2D array")

    valid = np.isfinite(disparity)

    if mask is not None:
        if mask.ndim != 2 or mask.shape != disparity.shape:
            raise ValueError("Mask and disparity dimensions do not match")

        valid &= mask == 255

    if not valid.any():
        raise ValueError("No valid disparity pixels to display")

    normalized = np.zeros(disparity.shape, dtype=np.uint8)

    cv2.normalize(
        disparity,
        normalized,
        alpha=0,
        beta=255,
        norm_type=cv2.NORM_MINMAX,
        dtype=cv2.CV_8U,
        mask=valid.astype(np.uint8),
    )

    colored = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
    colored[~valid] = 0
    return colored


def display_disparity(
    disparity: np.ndarray,
    mask: np.ndarray | None = None,
    window_name: str = "Disparity",
) -> None:
    colored = render_disparity(disparity, mask)

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1000, 700)
    cv2.imshow(window_name, colored)


def display_scene(scene: StereoScene) -> None:
    # cv2.namedWindow("Left", cv2.WINDOW_NORMAL)
    # cv2.namedWindow("Right", cv2.WINDOW_NORMAL)
    #
    # cv2.resizeWindow("Left", 1000, 700)
    # cv2.resizeWindow("Right", 1000, 700)
    #
    # cv2.imshow("Left", scene.left)
    # cv2.imshow("Right", scene.right)

    if scene.disparity_gt is not None:
        display_disparity(
            disparity=scene.disparity_gt,
            mask=scene.mask,
            window_name="Ground Truth Disparity",
        )
