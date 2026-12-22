"""Run after building libjelly_phase.so. No SDK or camera required."""
import unittest

import cv2
import numpy as np

from server.line_camera import LineCamera
from server.sensor_correction import OUTPUT_MODE, SensorCorrection
from tools.camera_web import CameraBench


def make(backend="cpp", height=8, **settings):
    return SensorCorrection(dict(mode=OUTPUT_MODE, phase_backend=backend,
                                 windows=[[0, 32], [96, 128]], **settings), 128, height)


class OutputRGB(unittest.TestCase):
    def test_sampling_and_border(self):
        data = np.random.default_rng(2).integers(0, 256, (16, 128, 3), np.uint8)
        a = data.astype(np.uint16)
        x = np.minimum(np.arange(128) + 1, 127)
        prev = np.maximum(np.arange(16) - 1, 0)
        expected = data.copy()
        expected[:, :, 2] = (a[prev][:, x, 2] + a[prev][:, np.minimum(x+1, 127), 2]+1)//2
        expected[:, :, 0] = (a[prev][:, x, 0] + a[:, x, 0]+1)//2
        for backend in ("cpp", "python"):
            sensor = make(backend, shifts={"R": None, "B": None})
            self.assertEqual(sensor.delay, 0)
            np.testing.assert_array_equal(sensor.align_output(data), expected)

    def test_stream_reset_and_backends(self):
        rng = np.random.default_rng(11)
        for h in (2, 4, 8, 16, 32):
            data = rng.integers(0, 256, (16*h, 128, 3), np.uint8)
            raw = data.copy()
            for cfg in [{}, dict(output_shifts={"R": [-4, 4], "B": [4, -4]}),
                        dict(output_shifts={"R": [0, 0], "B": [0, 0]}),
                        dict(output_shifts={"R": [-1.71, .48], "B": [3.8, -3.66]})]:
                ref = make("python", h, **cfg).align_output(data)
                for backend in ("python", "cpp"):
                    sensor = make(backend, h, **cfg)
                    np.testing.assert_array_equal(sensor.align_output(data), ref)
                    blocks = np.split(data, 16)
                    out = np.vstack([sensor.align_output(b, stream=True) for b in blocks])
                    np.testing.assert_array_equal(out[sensor.delay:], ref[:len(data)-sensor.delay])
                    sensor.reset()
                    np.testing.assert_array_equal(sensor.align_output(blocks[0], stream=True), out[:h])
                np.testing.assert_array_equal(raw, data)

    def test_after_matrix_on_stream_and_preview(self):
        cam = LineCamera()
        cam.width, cam.height, cam.channels = 2048, 8, 3
        bench = CameraBench(cam)
        cfg = dict(mode=OUTPUT_MODE, phase_backend="cpp")
        matrix = [[1, -.3, .1], [-.2, 1, .2], [-.1, .1, 1]]
        bench.apply(dict(revision=0, sensor_correction=cfg,
                         white_balance=[1.2, 1, .95], ccm=matrix))
        raw = np.random.default_rng(3).integers(0, 256, (32, 2048, 3), np.uint8)
        phase = SensorCorrection(dict(mode="phase_rows"), 2048, 8).apply(raw)
        baseline = cv2.transform(phase, cam.ccm)
        ref = SensorCorrection(dict(mode=OUTPUT_MODE), 2048, 8).align_output(baseline)
        np.testing.assert_array_equal(cam.process(raw), ref)
        chunks = [cam.process(b, stream=True) for b in np.split(raw, 4)]
        np.testing.assert_array_equal(np.vstack(chunks), ref)
        bench.apply(dict(revision=1, sensor_correction={"mode":"phase_rows"}))
        np.testing.assert_array_equal(cam.process(raw), baseline)

    def test_invalid_data(self):
        for pair in ([4.1, 0], [None, 0], [1, float("nan")], [1]):
            with self.assertRaises(ValueError):
                make(output_shifts={"R":pair, "B":[0,0]})
        with self.assertRaises(ValueError):
            make().align_output(np.zeros((8, 127, 3), np.uint8))
