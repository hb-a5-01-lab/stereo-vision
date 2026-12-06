# Stereo Vision Pipeline — Pseudocode

This document describes the complete implementation pseudocode for the `stereo_vision` package in `src/stereo_vision/`.

---

## 1. Data Structures & Configuration

```text
RECORD StereoCalibration:
    cam0: float64[3, 3]
    cam1: float64[3, 3]
    doffs: float
    baseline: float
    width: int
    height: int
    ndisp: int
    isint: bool or None
    vmin: int or None
    vmax: int or None
    dyavg: float or None
    dymax: float or None

RECORD StereoScene:
    left: uint8[H, W, 3]
    right: uint8[H, W, 3]
    calibration: string
    disparity_gt: float32[H, W] or None
    mask: uint8[H, W] or None
    calibration_data: StereoCalibration or None

CONSTANT SGBM_MODES = {
    "sgbm": STEREO_SGBM_MODE_SGBM,
    "hh": STEREO_SGBM_MODE_HH,
    "sgbm_3way": STEREO_SGBM_MODE_SGBM_3WAY,
    "hh4": STEREO_SGBM_MODE_HH4
}

RECORD SGBMConfig:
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
    mode: int = STEREO_SGBM_MODE_HH4
    scale: float = 0.5

    PROCEDURE VALIDATE():
        ASSERT num_disparities > 0 AND (num_disparities MOD 16 == 0)
        ASSERT block_size >= 1 AND (block_size MOD 2 == 1)
        ASSERT 0 < p1_multiplier < p2_multiplier
        ASSERT pre_filter_cap >= 0 AND uniqueness_ratio >= 0
        ASSERT speckle_window_size >= 0 AND speckle_range >= 0
        ASSERT mode IN VALUES(SGBM_MODES)
        ASSERT 0.0 < scale <= 1.0

RECORD SceneBenchmarkResult:
    scene: string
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
```

---

## 2. Data Loading & Calibration (`src/stereo_vision/data/`)

### 2.1 PFM Reader (`pfm.py`)

```text
FUNCTION read_pfm(path) -> (float32 array, abs_scale):
    OPEN path AS binary_file:
        FUNCTION read_header_line():
            LOOP:
                raw_line <- READ_LINE(binary_file)
                IF raw_line IS EOF: RAISE ValueError("Unexpected end of PFM header")
                text <- TRIM(DECODE_ASCII(raw_line))
                IF text IS NOT EMPTY AND NOT STARTS_WITH(text, "#"):
                    RETURN text

        magic <- read_header_line()
        IF magic == "Pf": channels <- 1
        ELSE IF magic == "PF": channels <- 3
        ELSE: RAISE ValueError("Invalid PFM format")

        tokens <- SPLIT(read_header_line())
        IF LENGTH(tokens) != 2: RAISE ValueError("Invalid PFM dimensions")
        width, height <- INT(tokens[0]), INT(tokens[1])
        IF width <= 0 OR height <= 0: RAISE ValueError("Invalid PFM image dimensions")

        scale <- FLOAT(read_header_line())
        IF scale == 0: RAISE ValueError("Invalid PFM scale factor: zero")

        endian <- "<" IF scale < 0 ELSE ">"
        data <- READ_FLOAT32_BUFFER(binary_file, endian)

        expected_size <- width * height * channels
        IF LENGTH(data) != expected_size:
            RAISE ValueError("Unexpected PFM element count")

        IF channels == 1:
            RESHAPE data TO (height, width)
        ELSE:
            RESHAPE data TO (height, width, channels)

        // PFM stores rows bottom-to-top; flip vertically to top-to-bottom.
        data <- COPY(FLIP_VERTICAL(data)) AS float32
        RETURN (data, ABS(scale))
```

### 2.2 Calibration Parser & Disparity Range Calculation (`calib.py`)

```text
FUNCTION _parse_intrinsics_matrix(raw_value) -> float64[3, 3]:
    stripped <- TRIM(raw_value)
    IF NOT (STARTS_WITH(stripped, "[") AND ENDS_WITH(stripped, "]")):
        RAISE ValueError("Invalid camera matrix format")

    rows <- SPLIT(SUBSTRING(stripped, 1, -1), ";")
    IF LENGTH(rows) != 3:
        RAISE ValueError("Camera matrix must have 3 rows")

    matrix <- FLOAT64_ARRAY([[FLOAT(v) FOR v IN SPLIT(row)] FOR row IN rows])
    IF SHAPE(matrix) != (3, 3):
        RAISE ValueError("Camera matrix must be 3x3")
    RETURN matrix

FUNCTION parse_calibration(text) -> StereoCalibration:
    fields <- EMPTY MAP
    FOR EACH line IN LINES(text):
        line <- TRIM(line)
        IF line IS EMPTY OR "=" NOT IN line: CONTINUE
        key, value <- SPLIT_ONCE(line, "=")
        fields[TRIM(key)] <- TRIM(value)

    required <- ["cam0", "cam1", "doffs", "baseline", "width", "height", "ndisp"]
    IF ANY key IN required IS MISSING FROM fields:
        RAISE ValueError("Missing required calibration fields")

    width <- INT(fields["width"])
    height <- INT(fields["height"])
    ndisp <- INT(fields["ndisp"])
    IF width <= 0 OR height <= 0 OR ndisp <= 0:
        RAISE ValueError("Calibration width, height, and ndisp must be positive")

    RETURN StereoCalibration(
        cam0 = _parse_intrinsics_matrix(fields["cam0"]),
        cam1 = _parse_intrinsics_matrix(fields["cam1"]),
        doffs = FLOAT(fields["doffs"]),
        baseline = FLOAT(fields["baseline"]),
        width = width,
        height = height,
        ndisp = ndisp,
        isint = BOOL(INT(fields["isint"])) IF "isint" IN fields ELSE None,
        vmin = INT(fields["vmin"]) IF "vmin" IN fields ELSE None,
        vmax = INT(fields["vmax"]) IF "vmax" IN fields ELSE None,
        dyavg = FLOAT(fields["dyavg"]) IF "dyavg" IN fields ELSE None,
        dymax = FLOAT(fields["dymax"]) IF "dymax" IN fields ELSE None
    )

FUNCTION compute_num_disparities(ndisp, scale = 1.0) -> int:
    IF ndisp <= 0: RAISE ValueError("ndisp must be positive")
    IF scale <= 0.0 OR scale > 1.0: RAISE ValueError("scale must be in (0.0, 1.0]")

    scaled <- CEIL(ndisp * scale)
    RETURN MAX(16, FLOOR((scaled + 15) / 16) * 16)
```

### 2.3 Scene Loader (`scene.py`)

```text
FUNCTION load_scene(input_dir, ground_truth_dir = None) -> StereoScene:
    left_path  <- input_dir / "im0.png"
    right_path <- input_dir / "im1.png"
    calib_path <- input_dir / "calib.txt"

    FOR EACH path IN [left_path, right_path, calib_path]:
        IF NOT IS_FILE(path): RAISE FileNotFoundError(path)

    left  <- LOAD_BGR_IMAGE(left_path)
    right <- LOAD_BGR_IMAGE(right_path)
    IF left IS None OR right IS None: RAISE RuntimeError("Failed to load images")
    IF SHAPE(left) != SHAPE(right): RAISE ValueError("Stereo images have different dimensions")

    calibration_text <- READ_TEXT(calib_path)
    calibration_data <- parse_calibration(calibration_text)
    IF (calibration_data.width, calibration_data.height) != (WIDTH(left), HEIGHT(left)):
        RAISE ValueError("Calibration dimensions do not match input image dimensions")

    disparity_gt <- None
    mask <- None

    IF ground_truth_dir IS NOT None:
        disparity_path <- ground_truth_dir / "disp0GT.pfm"
        mask_path <- ground_truth_dir / "mask0nocc.png"

        IF IS_FILE(disparity_path):
            disparity_gt, _ <- read_pfm(disparity_path)
            IF SHAPE(disparity_gt) != (HEIGHT(left), WIDTH(left)):
                RAISE ValueError("Ground-truth disparity dimensions mismatch")

        IF IS_FILE(mask_path):
            mask <- LOAD_GRAYSCALE_IMAGE(mask_path)
            IF mask IS None: RAISE RuntimeError("Failed to load ground-truth mask")
            IF SHAPE(mask) != (HEIGHT(left), WIDTH(left)):
                RAISE ValueError("Ground-truth mask dimensions mismatch")

    RETURN StereoScene(left, right, calibration_text, disparity_gt, mask, calibration_data)
```

---

## 3. Stereo Disparity Estimation (`src/stereo_vision/algorithms/sgbm.py`)

```text
FUNCTION _upsample_disparity(disparity, target_hw, scale, min_weight = 0.5) -> float32[H, W]:
    height, width <- target_hw
    valid  <- FLOAT32(IS_FINITE(disparity))
    filled <- WHERE(valid > 0, disparity, 0.0) AS float32

    // Normalized bilinear interpolation ignores NaN holes and avoids bleeding zeros across edges.
    numerator   <- RESIZE_BILINEAR(filled, (width, height))
    denominator <- RESIZE_BILINEAR(valid, (width, height))

    upsampled <- FULL_ARRAY((height, width), NaN, float32)
    keep <- denominator >= min_weight
    upsampled[keep] <- (numerator[keep] / denominator[keep]) / scale
    RETURN upsampled

FUNCTION compute_disparity(
    left, right,
    min_disparity = None, num_disparities = None, block_size = None,
    config = None
) -> float32[H, W]:

    IF SHAPE(left) != SHAPE(right):
        RAISE ValueError("Stereo images must have identical dimensions")
    IF NDIM(left) != 3 OR CHANNELS(left) != 3:
        RAISE ValueError("Input images must be 3-channel BGR images")

    cfg <- config IF config IS NOT None ELSE SGBMConfig()
    IF any of (min_disparity, num_disparities, block_size) is provided:
        cfg <- COPY cfg WITH provided overrides (re-validates SGBMConfig)

    left_gray  <- BGR_TO_GRAYSCALE(left)
    right_gray <- BGR_TO_GRAYSCALE(right)
    height, width <- SHAPE(left_gray)

    IF cfg.scale < 1.0:
        scaled_w   <- MAX(1, ROUND(width * cfg.scale))
        scaled_h   <- MAX(1, ROUND(height * cfg.scale))
        left_in    <- RESIZE_AREA(left_gray, (scaled_w, scaled_h))
        right_in   <- RESIZE_AREA(right_gray, (scaled_w, scaled_h))
        scaled_min <- ROUND(cfg.min_disparity * cfg.scale)
        scaled_num <- compute_num_disparities(cfg.num_disparities, scale = cfg.scale)
    ELSE:
        left_in    <- left_gray
        right_in   <- right_gray
        scaled_min <- cfg.min_disparity
        scaled_num <- cfg.num_disparities

    matcher <- CREATE_OPENCV_STEREO_SGBM(
        minDisparity      = scaled_min,
        numDisparities    = scaled_num,
        blockSize         = cfg.block_size,
        P1                = cfg.p1_multiplier * (cfg.block_size ^ 2),
        P2                = cfg.p2_multiplier * (cfg.block_size ^ 2),
        disp12MaxDiff     = cfg.disp12_max_diff,
        preFilterCap      = cfg.pre_filter_cap,
        uniquenessRatio   = cfg.uniqueness_ratio,
        speckleWindowSize = cfg.speckle_window_size,
        speckleRange      = cfg.speckle_range,
        mode              = cfg.mode
    )

    // OpenCV returns fixed-point Q4 disparities (scaled by 16).
    raw_disparity <- matcher.compute(left_in, right_in)
    disparity <- FLOAT32(raw_disparity) / 16.0

    // OpenCV sentinel for invalid disparities is raw_disparity <= (minDisparity - 1) * 16.
    invalid <- raw_disparity <= (scaled_min - 1) * 16
    disparity[invalid] <- NaN

    IF cfg.scale < 1.0:
        RETURN _upsample_disparity(disparity, (height, width), cfg.scale)
    RETURN disparity
```

---

## 4. Evaluation & Multi-Scene Benchmark (`src/stereo_vision/evaluation/`)

### 4.1 Disparity Metrics (`metrics.py`)

```text
FUNCTION evaluate_disparity(predicted, ground_truth, mask = None) -> map:
    IF NDIM(predicted) != 2 OR NDIM(ground_truth) != 2:
        RAISE ValueError("Predicted and ground-truth disparities must be 2D arrays")
    IF SHAPE(predicted) != SHAPE(ground_truth):
        RAISE ValueError("Predicted and ground-truth dimensions do not match")

    // Evaluable mask: finite ground truth and (if provided) non-occluded mask == 255.
    valid_gt <- IS_FINITE(ground_truth)
    IF mask IS NOT None:
        IF NDIM(mask) != 2 OR SHAPE(mask) != SHAPE(ground_truth):
            RAISE ValueError("Mask and ground-truth dimensions do not match")
        valid_gt <- valid_gt AND (mask == 255)

    IF NOT ANY(valid_gt): RAISE ValueError("No valid ground-truth pixels available")

    valid_pred <- IS_FINITE(predicted)
    evaluated  <- valid_gt AND valid_pred
    IF NOT ANY(evaluated): RAISE ValueError("No valid predicted disparities available")

    error         <- ABS(predicted[evaluated] - ground_truth[evaluated])
    total         <- COUNT(valid_gt)
    pred_count    <- COUNT(evaluated)
    invalid_count <- total - pred_count

    // Invalid predictions count as failures in Bad 1.0 / Bad 2.0, but are excluded from MAE / RMSE.
    bad_1_count <- COUNT(error > 1.0) + invalid_count
    bad_2_count <- COUNT(error > 2.0) + invalid_count

    RETURN {
        "mae":                 MEAN(error),
        "rmse":                SQRT(MEAN(error ^ 2)),
        "bad_1":               (bad_1_count / total) * 100.0,
        "bad_2":               (bad_2_count / total) * 100.0,
        "coverage":            (pred_count / total) * 100.0,
        "valid_pixels":        total,
        "predicted_pixels":    pred_count,
        "invalid_predictions": invalid_count
    }
```

### 4.2 Multi-Scene Benchmark Runner (`benchmark.py`)

```text
FUNCTION discover_scenes(input_root, ground_truth_root) -> list of (name, input_dir, gt_dir):
    IF NOT IS_DIR(input_root): RAISE FileNotFoundError(input_root)
    IF NOT IS_DIR(ground_truth_root): RAISE FileNotFoundError(ground_truth_root)

    scenes <- []
    FOR EACH entry IN SORTED_ENTRIES(input_root):
        IF NOT IS_DIR(entry): CONTINUE
        gt_dir <- ground_truth_root / entry.name
        IF IS_FILE(gt_dir / "disp0GT.pfm"):
            APPEND (entry.name, entry, gt_dir) TO scenes

    IF scenes IS EMPTY: RAISE ValueError("No matching scenes found")
    RETURN scenes

FUNCTION run_benchmark(input_root, ground_truth_root, base_config = None) -> list of SceneBenchmarkResult:
    cfg_template <- base_config IF base_config IS NOT None ELSE SGBMConfig()
    results <- []

    FOR EACH (name, in_dir, gt_dir) IN discover_scenes(input_root, ground_truth_root):
        scene <- load_scene(in_dir, gt_dir)
        IF scene.disparity_gt IS None OR scene.calibration_data IS None:
            CONTINUE

        num_disp  <- compute_num_disparities(scene.calibration_data.ndisp)
        scene_cfg <- COPY cfg_template WITH num_disparities = num_disp

        t0 <- HIGH_RES_CLOCK()
        predicted <- compute_disparity(scene.left, scene.right, config = scene_cfg)
        elapsed_ms <- (HIGH_RES_CLOCK() - t0) * 1000.0

        metrics <- evaluate_disparity(predicted, scene.disparity_gt, scene.mask)

        APPEND SceneBenchmarkResult(
            scene = name,
            width = WIDTH(scene.left),
            height = HEIGHT(scene.left),
            ndisp = scene.calibration_data.ndisp,
            time_ms = elapsed_ms,
            mae = metrics["mae"],
            rmse = metrics["rmse"],
            bad_1 = metrics["bad_1"],
            bad_2 = metrics["bad_2"],
            coverage = metrics["coverage"],
            valid_pixels = metrics["valid_pixels"],
            predicted_pixels = metrics["predicted_pixels"],
            invalid_predictions = metrics["invalid_predictions"]
        ) TO results

    RETURN results

FUNCTION export_csv(results, output_path):
    CREATE_PARENT_DIRS(output_path)
    WRITE CSV header and each result row to output_path

PROCEDURE benchmark_main():
    PARSE CLI args: input_root (default "datasets/input_data/MiddEval3/trainingF"),
                    --ground-truth (default "datasets/ground_truth/MiddEval3/trainingF"),
                    --scale (0.5), --mode ("hh4"), --block-size (3), --csv (optional)
    cfg <- SGBMConfig(block_size=args.block_size, mode=SGBM_MODES[args.mode], scale=args.scale)
    results <- run_benchmark(args.input_root, args.ground_truth, base_config=cfg)
    PRINT per-scene table (Scene, Size, ndisp, Time, MAE, RMSE, Bad1, Bad2, Cov)
    PRINT arithmetic MEAN row across all scenes
    IF args.csv IS NOT None:
        export_csv(results, args.csv)
```

---

## 5. Visualization (`src/stereo_vision/visualization/`)

### 5.1 Disparity Rendering & Display (`display.py`)

```text
FUNCTION render_disparity(disparity, mask = None) -> uint8[H, W, 3]:
    IF NDIM(disparity) != 2: RAISE ValueError("Disparity must be a 2D array")

    valid <- IS_FINITE(disparity)
    IF mask IS NOT None:
        IF NDIM(mask) != 2 OR SHAPE(mask) != SHAPE(disparity):
            RAISE ValueError("Mask and disparity dimensions do not match")
        valid <- valid AND (mask == 255)

    IF NOT ANY(valid): RAISE ValueError("No valid disparity pixels to display")

    normalized <- ZEROS(SHAPE(disparity), uint8)
    MINMAX_NORMALIZE(src=disparity, dst=normalized, range=[0, 255], mask=UINT8(valid))

    colored <- APPLY_COLORMAP(normalized, COLORMAP_TURBO)
    colored[NOT valid] <- (0, 0, 0)
    RETURN colored

PROCEDURE display_disparity(disparity, mask = None, window_name = "Disparity"):
    colored <- render_disparity(disparity, mask)
    SHOW_WINDOW(window_name, colored, size=(1000, 700))

PROCEDURE display_scene(scene):
    IF scene.disparity_gt IS NOT None:
        display_disparity(scene.disparity_gt, scene.mask, window_name="Ground Truth Disparity")
```

### 5.2 Error & Invalidity Map Rendering (`error_map.py`)

```text
PROCEDURE _validate_inputs(predicted, ground_truth, mask = None):
    IF NDIM(predicted) != 2 OR NDIM(ground_truth) != 2:
        RAISE ValueError("Disparities must be 2D arrays")
    IF SHAPE(predicted) != SHAPE(ground_truth):
        RAISE ValueError("Disparity dimensions do not match")
    IF mask IS NOT None AND (NDIM(mask) != 2 OR SHAPE(mask) != SHAPE(ground_truth)):
        RAISE ValueError("Mask dimensions do not match")

FUNCTION render_error_map(predicted, ground_truth, mask = None) -> uint8[H, W, 3]:
    _validate_inputs(predicted, ground_truth, mask)

    valid <- IS_FINITE(predicted) AND IS_FINITE(ground_truth)
    IF mask IS NOT None:
        valid <- valid AND (mask == 255)

    error <- FULL_ARRAY(SHAPE(ground_truth), NaN, float32)
    error[valid] <- ABS(predicted[valid] - ground_truth[valid])

    // Scale error by 10x and clip to [0, 255] (maps 0..25.5 px across full colormap).
    visualization <- ZEROS(SHAPE(ground_truth), uint8)
    visualization[valid] <- UINT8(CLIP(error[valid] * 10, 0, 255))

    colored <- APPLY_COLORMAP(visualization, COLORMAP_TURBO)
    colored[NOT valid] <- (0, 0, 0)
    RETURN colored

FUNCTION render_invalid_map(predicted, ground_truth, mask = None) -> uint8[H, W]:
    _validate_inputs(predicted, ground_truth, mask)

    valid_gt <- IS_FINITE(ground_truth)
    IF mask IS NOT None:
        valid_gt <- valid_gt AND (mask == 255)

    invalid <- valid_gt AND (NOT IS_FINITE(predicted))
    RETURN UINT8(invalid) * 255

PROCEDURE display_error_map(predicted, ground_truth, mask = None):
    SHOW_WINDOW("Disparity Error", render_error_map(predicted, ground_truth, mask), size=(1000, 700))

PROCEDURE display_invalid_map(predicted, ground_truth, mask = None):
    SHOW_WINDOW("Invalid Predictions", render_invalid_map(predicted, ground_truth, mask), size=(1000, 700))
```

---

## 6. Single-Scene CLI Pipeline (`src/stereo_vision/main.py`)

```text
PROCEDURE main():
    PARSE CLI args:
        input_dir (positional),
        --ground-truth (optional),
        --scale (0.5),
        --mode ("hh4"),
        --min-disparity (0),
        --num-disparities (optional; defaults from calib.txt ndisp),
        --block-size (3),
        --save-dir (optional),
        --no-display (false)

    scene <- load_scene(args.input_dir, args.ground_truth)
    calib <- scene.calibration_data

    num_disparities <- args.num_disparities IF args.num_disparities IS NOT None
                       ELSE compute_num_disparities(calib.ndisp)

    config <- SGBMConfig(
        min_disparity   = args.min_disparity,
        num_disparities = num_disparities,
        block_size      = args.block_size,
        mode            = SGBM_MODES[args.mode],
        scale           = args.scale
    )

    PRINT image dimensions, dtype, ground-truth availability, calibration metadata, and SGBM config

    t0 <- HIGH_RES_CLOCK()
    disparity <- compute_disparity(scene.left, scene.right, config = config)
    elapsed_time <- HIGH_RES_CLOCK() - t0

    PRINT disparity shape, dtype, finite pixel count, disparity min/max, and processing time (ms)

    IF scene.disparity_gt IS NOT None:
        PRINT ground-truth shape, dtype, finite/NaN/Inf counts, and GT min/max/mean
        metrics <- evaluate_disparity(disparity, scene.disparity_gt, scene.mask)
        PRINT MAE, RMSE, Bad 1.0, Bad 2.0, Coverage, valid/predicted/invalid pixel counts

    IF scene.mask IS NOT None:
        PRINT mask shape, dtype, unique values, nonzero count, and valid non-occluded count

    IF args.save_dir IS NOT None:
        CREATE_DIR(args.save_dir)
        SAVE_PNG(args.save_dir / "sgbm_disparity.png", render_disparity(disparity))
        IF scene.disparity_gt IS NOT None:
            SAVE_PNG(args.save_dir / "gt_disparity.png", render_disparity(scene.disparity_gt, scene.mask))
            SAVE_PNG(args.save_dir / "error_map.png", render_error_map(disparity, scene.disparity_gt, scene.mask))
            SAVE_PNG(args.save_dir / "invalid_map.png", render_invalid_map(disparity, scene.disparity_gt, scene.mask))

    IF NOT args.no_display:
        display_scene(scene)
        display_disparity(disparity, window_name = "SGBM Disparity")
        IF scene.disparity_gt IS NOT None:
            display_error_map(disparity, scene.disparity_gt, scene.mask)
            display_invalid_map(disparity, scene.disparity_gt, scene.mask)
        WAIT_FOR_KEY_PRESS()
        DESTROY_ALL_WINDOWS()
```
