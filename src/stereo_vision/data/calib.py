from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class StereoCalibration:
    """Parsed Middlebury stereo calibration metadata."""

    cam0: np.ndarray
    cam1: np.ndarray
    doffs: float
    baseline: float
    width: int
    height: int
    ndisp: int
    isint: bool | None = None
    vmin: int | None = None
    vmax: int | None = None
    dyavg: float | None = None
    dymax: float | None = None


def _parse_intrinsics_matrix(raw_value: str) -> np.ndarray:
    stripped = raw_value.strip()
    if not (stripped.startswith("[") and stripped.endswith("]")):
        raise ValueError(f"Invalid camera matrix format: {raw_value}")

    rows = stripped[1:-1].split(";")
    if len(rows) != 3:
        raise ValueError(f"Camera matrix must have 3 rows: {raw_value}")

    matrix = np.array(
        [[float(val) for val in row.split()] for row in rows],
        dtype=np.float64,
    )
    if matrix.shape != (3, 3):
        raise ValueError(f"Camera matrix must be 3x3, got {matrix.shape}")

    return matrix


def parse_calibration(text: str) -> StereoCalibration:
    """Parse a Middlebury `calib.txt` string into a `StereoCalibration`."""
    fields: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or "=" not in line:
            continue
        key, value = line.split("=", 1)
        fields[key.strip()] = value.strip()

    required = ("cam0", "cam1", "doffs", "baseline", "width", "height", "ndisp")
    missing = [key for key in required if key not in fields]
    if missing:
        raise ValueError(f"Missing required calibration fields: {', '.join(missing)}")

    width = int(fields["width"])
    height = int(fields["height"])
    ndisp = int(fields["ndisp"])

    if width <= 0 or height <= 0 or ndisp <= 0:
        raise ValueError("Calibration width, height, and ndisp must be positive")

    return StereoCalibration(
        cam0=_parse_intrinsics_matrix(fields["cam0"]),
        cam1=_parse_intrinsics_matrix(fields["cam1"]),
        doffs=float(fields["doffs"]),
        baseline=float(fields["baseline"]),
        width=width,
        height=height,
        ndisp=ndisp,
        isint=bool(int(fields["isint"])) if "isint" in fields else None,
        vmin=int(fields["vmin"]) if "vmin" in fields else None,
        vmax=int(fields["vmax"]) if "vmax" in fields else None,
        dyavg=float(fields["dyavg"]) if "dyavg" in fields else None,
        dymax=float(fields["dymax"]) if "dymax" in fields else None,
    )


def compute_num_disparities(ndisp: int, scale: float = 1.0) -> int:
    """Round scaled disparity range up to a positive multiple of 16 for OpenCV."""
    if ndisp <= 0:
        raise ValueError("ndisp must be positive")
    if scale <= 0.0 or scale > 1.0:
        raise ValueError("scale must be in (0.0, 1.0]")

    scaled = math.ceil(ndisp * scale)
    return max(16, ((scaled + 15) // 16) * 16)
