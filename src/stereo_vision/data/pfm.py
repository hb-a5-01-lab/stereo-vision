from pathlib import Path

import numpy as np


def read_pfm(path: Path) -> tuple[np.ndarray, float]:
    path = Path(path)

    with path.open("rb") as file:

        def read_header_line() -> str:
            while True:
                line = file.readline()

                if not line:
                    raise ValueError("Unexpected end of PFM header")

                line = line.decode("ascii").strip()

                if line and not line.startswith("#"):
                    return line

        magic = read_header_line()

        if magic == "Pf":
            channels = 1
        elif magic == "PF":
            channels = 3
        else:
            raise ValueError(f"Invalid PFM format: {magic}")

        dimensions = read_header_line().split()

        if len(dimensions) != 2:
            raise ValueError("Invalid PFM dimensions")

        width, height = map(int, dimensions)

        if width <= 0 or height <= 0:
            raise ValueError("Invalid PFM image dimensions")

        scale = float(read_header_line())

        if scale == 0:
            raise ValueError("Invalid PFM scale factor: zero")

        endian = "<" if scale < 0 else ">"

        dtype = np.dtype(endian + "f4")
        data = np.frombuffer(file.read(), dtype=dtype)

        expected_size = width * height * channels

        if data.size != expected_size:
            raise ValueError(f"Expected {expected_size} values, got {data.size}")

        if channels == 1:
            data = data.reshape(height, width)
        else:
            data = data.reshape(height, width, channels)

        data = np.flipud(data).copy()
        data = data.astype(np.float32)

        return data, abs(scale)
