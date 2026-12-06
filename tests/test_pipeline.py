from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from stereo_vision.algorithms.sgbm import SGBMConfig, compute_disparity
from stereo_vision.data.calib import compute_num_disparities, parse_calibration
from stereo_vision.data.pfm import read_pfm
from stereo_vision.evaluation.metrics import evaluate_disparity
from stereo_vision.visualization.display import render_disparity
from stereo_vision.visualization.error_map import (
    render_error_map,
    render_invalid_map,
)


class TestCalibration(unittest.TestCase):
    def test_parse_calibration_test_and_train(self) -> None:
        sample = (
            "cam0=[1000 0 320; 0 1000 240; 0 0 1]\n"
            "cam1=[1000 0 350; 0 1000 240; 0 0 1]\n"
            "doffs=30.0\n"
            "baseline=160.5\n"
            "width=640\n"
            "height=480\n"
            "ndisp=290\n"
        )
        calib = parse_calibration(sample)
        self.assertEqual(calib.width, 640)
        self.assertEqual(calib.height, 480)
        self.assertEqual(calib.ndisp, 290)
        self.assertAlmostEqual(calib.baseline, 160.5)
        self.assertIsNone(calib.vmin)
        self.assertEqual(calib.cam0.shape, (3, 3))

    def test_compute_num_disparities_multiple_of_16(self) -> None:
        self.assertEqual(compute_num_disparities(290, scale=1.0), 304)
        self.assertEqual(compute_num_disparities(290, scale=0.5), 160)
        self.assertEqual(compute_num_disparities(256, scale=1.0), 256)
        self.assertEqual(compute_num_disparities(10, scale=0.5), 16)


class TestPFM(unittest.TestCase):
    def test_read_pfm_grayscale_flip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.pfm"
            arr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype="<f4")
            # PFM stores rows bottom-to-top
            with path.open("wb") as handle:
                handle.write(b"Pf\n2 2\n-0.5\n")
                handle.write(np.flipud(arr).tobytes())

            loaded, scale = read_pfm(path)
            self.assertAlmostEqual(scale, 0.5)
            np.testing.assert_allclose(loaded, arr)


class TestSGBM(unittest.TestCase):
    def test_config_validation(self) -> None:
        with self.assertRaises(ValueError):
            SGBMConfig(num_disparities=290)
        with self.assertRaises(ValueError):
            SGBMConfig(block_size=4)
        with self.assertRaises(ValueError):
            SGBMConfig(p1_multiplier=32, p2_multiplier=16)
        with self.assertRaises(ValueError):
            SGBMConfig(scale=1.5)

    def test_compute_disparity_shifted_texture(self) -> None:
        rng = np.random.default_rng(42)
        h, w = 120, 200
        pattern = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        shift = 16
        right = np.roll(pattern, -shift, axis=1)

        cfg = SGBMConfig(
            min_disparity=0,
            num_disparities=32,
            block_size=3,
            mode=cv2.STEREO_SGBM_MODE_HH4,
            scale=0.5,
        )
        disp = compute_disparity(pattern, right, config=cfg)
        self.assertEqual(disp.shape, (h, w))
        self.assertEqual(disp.dtype, np.float32)

        center = disp[20:-20, 48:-20]
        finite = center[np.isfinite(center)]
        self.assertGreater(finite.size, center.size * 0.8)
        self.assertAlmostEqual(float(np.median(finite)), float(shift), delta=1.0)


class TestMetricsAndVisualization(unittest.TestCase):
    def test_evaluate_disparity_policy(self) -> None:
        pred = np.array([[10.0, np.nan], [11.5, 10.0]], dtype=np.float32)
        gt = np.array([[10.0, 10.0], [10.0, 20.0]], dtype=np.float32)
        mask = np.array([[255, 255], [255, 128]], dtype=np.uint8)

        res = evaluate_disparity(pred, gt, mask)
        self.assertEqual(res["valid_pixels"], 3)
        self.assertEqual(res["predicted_pixels"], 2)
        self.assertEqual(res["invalid_predictions"], 1)
        self.assertAlmostEqual(res["mae"], 0.75)
        self.assertAlmostEqual(res["bad_1"], 2 / 3 * 100, places=4)
        self.assertAlmostEqual(res["bad_2"], 1 / 3 * 100, places=4)

    def test_visualization_render_and_validation(self) -> None:
        pred = np.array([[10.0, np.nan], [np.nan, np.nan]], dtype=np.float32)
        gt = np.array([[10.0, 10.0], [10.0, np.inf]], dtype=np.float32)
        mask = np.array([[255, 255], [128, 255]], dtype=np.uint8)

        inv = render_invalid_map(pred, gt, mask)
        self.assertEqual(inv.dtype, np.uint8)
        self.assertEqual(inv[0, 0], 0)    # valid GT, valid pred
        self.assertEqual(inv[0, 1], 255)  # valid GT, invalid pred
        self.assertEqual(inv[1, 0], 0)    # occluded GT
        self.assertEqual(inv[1, 1], 0)    # non-finite GT

        err = render_error_map(pred, gt, mask)
        self.assertEqual(err.shape, (2, 2, 3))
        disp_vis = render_disparity(gt, mask)
        self.assertEqual(disp_vis.shape, (2, 2, 3))

        with self.assertRaises(ValueError):
            render_invalid_map(np.ones((2, 2, 1)), gt, mask)
        with self.assertRaises(ValueError):
            render_invalid_map(pred, gt, np.ones((3, 3), dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
