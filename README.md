# Stereo Vision Pipeline Version-1

Classical stereo disparity estimation, evaluation, and diagnostic visualization pipeline built in Python with OpenCV and NumPy. Developed as the perception foundation for a stereo-camera-equipped robot arm, with an eventual target of embedded deployment (e.g., Raspberry Pi).

---

## Environment & Requirements

- **Python**: `>= 3.12`
- **Package Manager**: `uv`
- **Dependencies** (from `pyproject.toml`):
  - `numpy >= 2.5.5` (tested with `2.5.5`)
  - `opencv-python >= 5.1.0.95` (tested with `5.1.0`)
- **GUI Compatibility (Wayland sessions)**: OpenCV's Qt backend uses `QT_QPA_PLATFORM=xcb` on Wayland/XWayland systems.

Install/sync dependencies with:

```bash
uv sync
```

---

## Project Structure

```text
.
├── .python-version
├── datasets
│   ├── ground_truth
│   │   └── MiddEval3
│   │       └── trainingF
│   └── input_data
│       └── MiddEval3
│           ├── testF
│           └── trainingF
├── pyproject.toml
├── README.md
├── setup_datasets.sh
├── src
│   └── stereo_vision
│       ├── __init__.py
│       ├── __pycache__
│       │   ├── __init__.cpython-312.pyc
│       │   └── main.cpython-312.pyc
│       ├── algorithms
│       │   ├── __init__.py
│       │   ├── __pycache__
│       │   └── sgbm.py
│       ├── data
│       │   ├── __init__.py
│       │   ├── __pycache__
│       │   ├── calib.py
│       │   ├── pfm.py
│       │   └── scene.py
│       ├── evaluation
│       │   ├── __init__.py
│       │   ├── __pycache__
│       │   ├── benchmark.py
│       │   └── metrics.py
│       ├── main.py
│       └── visualization
│           ├── __init__.py
│           ├── __pycache__
│           ├── display.py
│           └── error_map.py
├── tests
│   ├── __pycache__
│   │   └── test_pipeline.cpython-312.pyc
│   └── test_pipeline.py
└── uv.lock
```

---

## Dataset Setup (Middlebury Evaluation 3)

Run the setup script from the project root to download and extract both datasets:

```bash
chmod +x setup_datasets.sh
./setup_datasets.sh
```

The script uses `curl` to download the Middlebury Evaluation 3 archives, extracts them into their respective directories, and deletes the ZIP archives after successful extraction.

The resulting directory structure is:

```text
datasets/
├── ground_truth/
│   └── MiddEval3/
│       └── trainingF/       # Ground truth for 15 training scenes
└── input_data/
    └── MiddEval3/
        ├── trainingF/       # Rectified stereo images & calibration (15 scenes)
        └── testF/           # Test scenes without ground truth (15 scenes)
```

Each scene directory under `input_data/MiddEval3/<split>/<scene>/` contains:

- `im0.png`, `im1.png` — rectified left and right BGR images
- `calib.txt` — intrinsics (`cam0`, `cam1`), `doffs`, `baseline`, `width`, `height`, `ndisp` (plus training-only `vmin`/`vmax`/`isint`/`dyavg`/`dymax` in `trainingF`)

Corresponding ground-truth directories under `ground_truth/MiddEval3/trainingF/<scene>/` contain:

- `disp0GT.pfm` — ground-truth disparity in pixels (raw float32 values preserved; not multiplied by PFM `abs(scale)`)
- `mask0nocc.png` — validity mask (`0`: invalid, `128`: occluded, `255`: valid non-occluded)

> **Note:** Prediction only uses `ndisp` from `calib.txt` (which is present in both `trainingF` and `testF`). Training-only `vmin`/`vmax` bounds are never used during prediction.

---

## Usage

### 1. Run a Single Scene (Interactive GUI)

Using module execution or the `stereo-vision` script entrypoint:

```bash
QT_QPA_PLATFORM=xcb uv run python -m stereo_vision.main \
    datasets/input_data/MiddEval3/trainingF/Adirondack \
    --ground-truth datasets/ground_truth/MiddEval3/trainingF/Adirondack
```

Or via the installed script:

```bash
QT_QPA_PLATFORM=xcb uv run stereo-vision \
    datasets/input_data/MiddEval3/trainingF/Adirondack \
    --ground-truth datasets/ground_truth/MiddEval3/trainingF/Adirondack
```

Press any key in an OpenCV window to close all windows.

### 2. Run Headless and/or Save Visualization PNGs

```bash
uv run python -m stereo_vision.main \
    datasets/input_data/MiddEval3/trainingF/Adirondack \
    --ground-truth datasets/ground_truth/MiddEval3/trainingF/Adirondack \
    --no-display \
    --save-dir outputs/adirondack
```

Saved files when `--save-dir` is provided:

- `sgbm_disparity.png` — predicted disparity (`COLORMAP_TURBO`, invalid pixels black)
- `gt_disparity.png` — masked ground-truth disparity
- `error_map.png` — absolute error scaled by `10x` and clipped to `[0, 255]` (`0–25.5 px`)
- `invalid_map.png` — binary map (`255` = valid non-occluded ground truth with invalid prediction; `0` = all other pixels)

#### Single-Scene CLI Options

| Flag                             | Default                  | Description                                                      |
| :------------------------------- | :----------------------- | :--------------------------------------------------------------- |
| `--ground-truth PATH`            | `None`                   | Optional ground-truth directory (`disp0GT.pfm`, `mask0nocc.png`) |
| `--scale FLOAT`                  | `0.5`                    | Input scale factor in `(0.0, 1.0]`                               |
| `--mode {sgbm,hh,sgbm_3way,hh4}` | `hh4`                    | OpenCV `StereoSGBM` mode                                         |
| `--min-disparity INT`            | `0`                      | Minimum disparity in full-resolution pixels                      |
| `--num-disparities INT`          | from `calib.txt` `ndisp` | Disparity range (multiple of 16) in full-resolution pixels       |
| `--block-size INT`               | `3`                      | Odd matching block size (`>= 1`)                                 |
| `--save-dir PATH`                | `None`                   | Optional directory to write PNG visualizations                   |
| `--no-display`                   | `False`                  | Skip opening OpenCV GUI windows                                  |

### 3. Run the Multi-Scene Benchmark

Evaluates all scenes present in both the input and ground-truth roots and optionally exports per-scene metrics to CSV:

```bash
uv run python -m stereo_vision.evaluation.benchmark \
    datasets/input_data/MiddEval3/trainingF \
    --ground-truth datasets/ground_truth/MiddEval3/trainingF \
    --csv outputs/trainingF_benchmark.csv
```

Supports `--scale`, `--mode`, `--block-size`, and `--csv`.

### 4. Run Unit Tests

```bash
uv run python -m unittest discover -s tests -v
```

---

## Algorithm & Evaluation Details

### StereoSGBM Configuration (`SGBMConfig`)

Default parameters in `src/stereo_vision/algorithms/sgbm.py`:

- `scale = 0.5` (downsamples inputs via `cv2.INTER_AREA` and upsamples valid disparities via normalized valid-mask bilinear interpolation with weight threshold `0.5`)
- `mode = cv2.STEREO_SGBM_MODE_HH4`
- `min_disparity = 0`, `num_disparities = ceil(ndisp / 16) * 16` (scaled internally when `scale < 1.0`)
- `block_size = 3`
- `P1 = 8 * block_size**2`, `P2 = 64 * block_size**2`
- `preFilterCap = 63`, `uniquenessRatio = 10`, `disp12MaxDiff = 1`
- `speckleWindowSize = 200`, `speckleRange = 2`
- Invalid OpenCV sentinel (`raw_disparity <= (min_disparity - 1) * 16`) is converted to `np.nan`.

### Evaluation Policy (`evaluate_disparity`)

- **Evaluable mask**: `(mask == 255) & np.isfinite(ground_truth)` (non-occluded, finite ground truth).
- **MAE & RMSE**: computed strictly over pixels where both ground truth and prediction are finite.
- **Bad 1.0 / Bad 2.0**: percentage of evaluable ground-truth pixels with `|pred - gt| > 1.0` (or `2.0`), **counting invalid predictions as failures**.
- **Coverage**: percentage of evaluable ground-truth pixels with a finite prediction.

Because invalid predictions are left sparse (`NaN`) rather than interpolated/filled, these metrics reflect sparse SGBM accuracy + coverage rather than the official Middlebury dense-submission leaderboard protocol.

---

## Test & Benchmark Results

### Unit Tests

Command: `uv run python -m unittest discover -s tests -v`

- **Result**: **7/7 tests passed** in `0.163s` (`TestCalibration`, `TestPFM`, `TestSGBM`, `TestMetricsAndVisualization`).

### Adirondack Comparison (Original Baseline vs. Current Default)

| Configuration                                                     |  Time (ms) |   MAE (px) |   RMSE (px) |    Bad 1.0 |    Bad 2.0 |   Coverage |
| :---------------------------------------------------------------- | ---------: | ---------: | ----------: | ---------: | ---------: | ---------: |
| Original baseline (`min=33, num=224, bs=5, scale=1.0, sgbm_3way`) |    1409.24 |     5.3760 |     22.0069 |     50.47% |     43.92% |     64.62% |
| **Current default (`min=0, num=304, bs=3, scale=0.5, hh4`)**      | **491.68** | **2.3517** | **12.0258** | **36.03%** | **26.07%** | **81.27%** |

### Full `MiddEval3/trainingF` Benchmark (15 Scenes, Current Default)

Command: `uv run python -m stereo_vision.evaluation.benchmark` (`scale=0.5`, `mode=hh4`, `block_size=3`)

| Scene       | Size      | ndisp | Time(ms)  | MAE       | RMSE       | Bad1       | Bad2       | Cov        |
| ----------- | --------- | ----- | --------- | --------- | ---------- | ---------- | ---------- | ---------- |
| Adirondack  | 2872x1984 | 290   | 450.4     | 2.352     | 12.026     | 36.03%     | 26.07%     | 81.27%     |
| ArtL        | 1388x1108 | 256   | 85.9      | 2.882     | 11.193     | 38.96%     | 29.84%     | 76.86%     |
| Jadeplant   | 2636x1988 | 640   | 674.5     | 7.383     | 37.399     | 47.30%     | 41.88%     | 66.76%     |
| Motorcycle  | 2964x1988 | 280   | 423.1     | 1.752     | 9.642      | 28.92%     | 17.36%     | 90.54%     |
| MotorcycleE | 2964x1988 | 280   | 419.1     | 2.910     | 15.509     | 39.33%     | 30.24%     | 76.95%     |
| Piano       | 2828x1924 | 260   | 380.7     | 2.053     | 6.972      | 33.47%     | 27.97%     | 81.97%     |
| PianoL      | 2828x1924 | 260   | 382.3     | 14.045    | 46.380     | 60.12%     | 53.68%     | 56.74%     |
| Pipes       | 2940x1940 | 300   | 443.6     | 2.554     | 14.278     | 25.90%     | 18.90%     | 87.44%     |
| Playroom    | 2796x1904 | 330   | 441.4     | 2.591     | 11.187     | 45.65%     | 34.10%     | 77.60%     |
| Playtable   | 2720x1852 | 290   | 393.6     | 6.329     | 15.659     | 55.28%     | 45.91%     | 73.98%     |
| PlaytableP  | 2724x1848 | 290   | 387.0     | 1.662     | 6.887      | 31.98%     | 25.61%     | 82.20%     |
| Recycle     | 2880x1944 | 260   | 403.0     | 1.456     | 6.506      | 35.10%     | 24.44%     | 84.18%     |
| Shelves     | 2952x1988 | 240   | 384.5     | 4.416     | 12.415     | 60.09%     | 49.75%     | 65.38%     |
| Teddy       | 1800x1500 | 256   | 160.3     | 1.145     | 5.187      | 25.89%     | 17.07%     | 88.24%     |
| Vintage     | 2888x1920 | 760   | 879.4     | 3.932     | 20.185     | 56.53%     | 48.84%     | 61.52%     |
| **MEAN**    | ---       | ---   | **420.6** | **3.831** | **15.428** | **41.37%** | **32.78%** | **76.78%** |

### Benchmark Table Explanation

The table reports the performance of the StereoSGBM pipeline across all 15 Middlebury training scenes using the current default configuration (`scale=0.5`, `mode=hh4`, `block_size=3`).

| Column        | Description                                                                                                                                 |
| :------------ | :------------------------------------------------------------------------------------------------------------------------------------------ |
| **Scene**     | Name of the Middlebury stereo scene being evaluated.                                                                                        |
| **Size**      | Resolution of the input stereo images (`width × height`).                                                                                   |
| **`ndisp`**   | Disparity search range specified in the scene's `calib.txt`.                                                                                |
| **Time (ms)** | Time taken to compute the disparity map for the scene, in milliseconds.                                                                     |
| **MAE (px)**  | Mean Absolute Error: average absolute difference between predicted and ground-truth disparity, in pixels. Lower is better.                  |
| **RMSE (px)** | Root Mean Squared Error: square root of the mean squared disparity error, in pixels. Penalizes larger errors more heavily. Lower is better. |
| **Bad 1.0**   | Percentage of evaluable pixels with disparity error greater than 1 pixel. Lower is better.                                                  |
| **Bad 2.0**   | Percentage of evaluable pixels with disparity error greater than 2 pixels. Lower is better.                                                 |
| **Coverage**  | Percentage of evaluable ground-truth pixels for which the algorithm produced a valid disparity prediction. Higher is better.                |
| **MEAN**      | Arithmetic mean of the corresponding metrics across all 15 scenes.                                                                          |

**Interpretation:** MAE, RMSE, Bad 1.0, and Bad 2.0 measure disparity accuracy, while Coverage measures prediction completeness. Invalid predictions (`NaN`) count as failures for the Bad 1.0/2.0 metrics but are excluded from MAE and RMSE calculations. Consequently, accuracy metrics should always be considered alongside coverage.
