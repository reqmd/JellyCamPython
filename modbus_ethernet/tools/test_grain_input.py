"""Offline checks. Run python3 -m tools.test_grain_input from modbus_ethernet."""
import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from server.grain_input import CropCorrection, MODES, choose_class, class0_rule
from server.stream_detector import make_stream_detector
from server.grain_input import CropQuality, foreground_area
from server.model_input import ResizeSpec, resize_pad
from server.backends.cpp_prepare_backend import CppPrepare


class Base:
    """Provide an in-memory STREAM snapshot with two components and nonzero x offset."""
    def __init__(self, bg, h, bg_rows):
        self.full_bg, self.buf_pieces, self.H = bg, 64, h
        self._history_first, self.total = 900, 920
        self.ker_open = self.ker_close = np.ones((1, 1), np.uint8)

    def _rows_band(self, start, height, left, right):
        return self.image[:, left:right].copy()

    def _snapshot_timings(self, lo, hi):
        return [(r / 8000, 0.) for r in range(lo, hi)]


class TestGrainInput(unittest.TestCase):
    def test_geometry(self):
        self.assertEqual(ResizeSpec.from_config({}).dimensions(9, 6, 48, 48), (48, 32))
        self.assertEqual(ResizeSpec('pad').dimensions(9, 6, 48, 48), (9, 6))
        self.assertEqual(ResizeSpec('fixed_scale', .5).dimensions(9, 6, 48, 48), (4, 3))
        for mode in ('fit', 'pad', 'fixed_scale'):
            self.assertEqual(ResizeSpec(mode).dimensions(64, 32, 32, 32), (32, 16))
        for bad in (0, -1, True, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                ResizeSpec('fixed_scale', bad)

    def test_quality(self):
        self.assertEqual(foreground_area(np.eye(3, dtype=np.uint8).reshape(1, 3, 3)), 3)
        for mode, expected in [('off', (False, False)), ('report', (True, False)), ('skip', (True, True))]:
            q = CropQuality.parse(dict(mode=mode, min_area=100))
            self.assertEqual(q.check(99), expected)
            self.assertEqual(q.check(100), (False, False))
        for bad in [dict(mode='wrong'), dict(min_area=0), dict(min_area=True), dict(typo=1)]:
            with self.assertRaises(ValueError):
                CropQuality.parse(bad)

    def test_prepare(self):
        prepare = CppPrepare()
        img = np.random.default_rng(1).integers(0, 256, (9, 27, 3), dtype=np.uint8)
        for spec in (ResizeSpec(), ResizeSpec('pad'), ResizeSpec('fixed_scale', .5)):
            for w, h in ((32, 32), (16, 10)):
                expect = resize_pad(img, w, h, spec=spec)[:, :, ::-1]
                np.testing.assert_array_equal(prepare(img, w, h, spec.cap)[0], expect)

    def test_threshold(self):
        for classes in (['1', '0'], ['0', '1']):
            rule = class0_rule(classes, .82)
            for p, target in [(.5, '1'), (.81, '1'), (.83, '0')]:
                scores = [p if c == '0' else 1-p for c in classes]
                i, conf = choose_class(np.log(scores), rule)
                self.assertEqual(classes[i], target)
                self.assertAlmostEqual(conf, scores[i])
        self.assertEqual(choose_class(np.zeros(2), None), (0, .5))
        self.assertEqual(choose_class(np.zeros(2), class0_rule(['1','0'], .5)), (1, .5))
        for bad in [0, 1, True, '0.82', float('nan')]:
            with self.assertRaises(ValueError):
                class0_rule(['0', '1'], bad)
        with self.assertRaises(ValueError):
            class0_rule(['0', '2'], .82)

    def test_mask(self):
        img = np.full((5, 6, 3), (150, 75, 100), np.uint8)
        bg = np.zeros((20, 3), np.uint8)
        bg[10:16, 2] = [45, 44, 41, 44, 230, 255]
        img[2, 2, 2] = 10
        result = CropCorrection('red_delta').apply(img, 10, bg)
        expected = np.zeros_like(img)
        expected[:, 1:4] = img[:, 1:4]
        np.testing.assert_array_equal(result, expected)
        for mode in MODES:
            small = img[:1, :1]
            np.testing.assert_array_equal(CropCorrection(mode).apply(small, 10, bg), small)
        for bad in [dict(mode='unknown'), dict(red_delta=255), dict(min_pixels=0)]:
            with self.assertRaises(ValueError):
                CropCorrection.parse(bad)

    def test_paths(self):
        image = np.random.default_rng(13).integers(1, 256, (20, 500, 3), dtype=np.uint8)
        bg = np.zeros((500, 3), np.uint8)
        bg[:, 2] = np.arange(500) % 90
        bounds = [(290, 314), (325, 352)]
        runs = [(900+y, a, b) for y in range(20) for a, b in bounds]
        track = SimpleNamespace(x0=290, x1=352, lo=900, last=919, runs=runs, ident=1)
        for mode in MODES:
            spec = CropCorrection.parse(dict(mode=mode))
            for backend, fast, cap in [('python', False, 0), ('cpp', False, 0),
                                       ('cpp', True, 0), ('cpp', True, 1), ('cpp', True, .6)]:
                cfg = dict(X0=280, X1=490, GAP_ROWS=3, MIN_ROWS=1, MIN_AREA=10,
                           TH=30, EDGE_OLD=0, MEDIAN_KERNEL=1, COL_STEP=1,
                           TOUCH_PIXELS=1, _row_median=None, CLOSE_K=1, OPEN_K=1,
                           CENTER_VALVE_TIMING=True, STREAM_SNAPSHOT_BAND=True,
                           CUT_BACKEND=backend, CUT_PREPARE_NPU=fast, CROP_CORRECTION=spec)
                det = make_stream_detector(Base, cfg)(bg, 8)
                det.image, det._current_track = image, track
                snap = det.snapshot_track(900, 920)
                det.full_bg = np.zeros_like(bg)  # background replaced while queued
                if fast:
                    snap['npu_size'] = (27, 21, cap, True)
                objects, edges = det.extract_snapshot(snap)
                self.assertEqual((len(objects), edges, det._cut_cpp_errors), (2, 0, 0))
                for obj, (a, b) in zip(objects, bounds):
                    self.assertEqual((obj['x0'], obj['x1'], obj['area'], obj['center_row']),
                                     (a, b, (b-a)*20, 909.5))
                    ref = spec.apply(image[:, a:b], a, bg)
                    if fast:
                        self.assertEqual(obj['post_area'], foreground_area(ref))
                        scale = min(27/(b-a), 21/20, cap or float('inf'))
                        w, h = round((b-a)*scale), round(20*scale)
                        x, y = (27-w)//2, (21-h)//2
                        out = np.zeros((1, 21, 27, 3), np.uint8)
                        out[0, y:y+h, x:x+w] = cv2.resize(ref, (w,h))[:,:,::-1]
                        np.testing.assert_array_equal(obj['npu_input'], out)
                    else:
                        np.testing.assert_array_equal(obj['crop'], ref)


if __name__ == '__main__':
    unittest.main(verbosity=2)
