"""Hardware-free checks: python3 -m unittest tools.test_sensor_correction"""
import unittest
import json
from tempfile import TemporaryDirectory
from pathlib import Path

import cv2
import numpy as np

from server.line_camera import LineCamera
from server.sensor_correction import SensorCorrection, MODES
from tools.camera_web import CameraBench
from tools.correction_trial import measure_gap, shifts_from_target, replay_height
from tools.grain_wait import wait_frame
from server import line_camera as lc


WINDOWS = [[0, 32], [96, 128]]
SHIFTS = {"R": [-1.5, 1.25], "B": [.5, -2.5]}


def fixture():
    original = np.full((64, 128, 3), (128, 80, 40), np.uint8)
    original[::2, 44:66] += 30
    original[1::2, 70:86] += 48
    raw = original.copy()
    raw[::2] += 10
    raw[1::2] -= 10
    raw[::4, 1::2, 1] -= 24
    raw[1::4, ::2, 1] += 24
    return raw, original


def make(mode, **cfg):
    return SensorCorrection(dict(mode=mode, windows=WINDOWS, **cfg), 128, 8)


class TestCorrection(unittest.TestCase):
    def test_control_and_grid(self):
        raw, _ = fixture()
        self.assertIs(make("off").apply(raw), raw)
        self.assertEqual(measure_gap(np.tile(raw, (1, 16, 1)), WINDOWS), -24)
        out = make("grid").apply(raw)
        np.testing.assert_array_equal(out[:, :, ::2], raw[:, :, ::2])
        np.testing.assert_array_equal(out[2::4], raw[2::4])
        self.assertTrue(np.all(out[::2, :32, 1] == 90))
        self.assertTrue(np.all(out[1::2, :32, 1] == 70))

    def test_rows_preserve_detail(self):
        raw, original = fixture()
        out = make("grid_rows").apply(raw)
        np.testing.assert_array_equal(out[:, :32], original[:, :32])
        np.testing.assert_array_equal(out[:, 46:64], original[:, 46:64])
        np.testing.assert_array_equal(out[:, 72:84], original[:, 72:84])
        only_g = make("grid_rows", row_channels="G").apply(raw)
        np.testing.assert_array_equal(only_g[:, :, ::2], raw[:, :, ::2])

    def test_blocked_reference(self):
        raw, _ = fixture()
        raw[0, :32] = 230
        out = make("grid_rows").apply(raw)
        np.testing.assert_array_equal(out[0], raw[0])
        np.testing.assert_array_equal(out[1], make("grid").apply(raw)[1])

    def test_stream_matches_frame(self):
        raw, _ = fixture()
        saved = raw.copy()
        for mode in MODES:
            for channels in ("G", "BGR"):
                c = make(mode, shifts=SHIFTS, row_channels=channels)
                ref = c.apply(raw)
                out = np.vstack([c.apply(block, stream=True) for block in np.split(raw, 8)])
                np.testing.assert_array_equal(out[c.delay:], ref[:len(raw)-c.delay])
                c.reset()
                np.testing.assert_array_equal(c.apply(raw[:8], stream=True), out[:8])
        np.testing.assert_array_equal(raw, saved)

    def test_phase_heights_and_boundaries(self):
        for h in (2, 4, 6, 8, 16, 32):
            raw = np.random.default_rng(h).integers(0, 256, (3*h, 128, 3), np.uint8)
            ref = raw.copy()
            for y in range(len(raw)):
                if y % h in (0, h-1):
                    continue
                for x in range(1 - y % 2, 128, 2):
                    left, right = (x-1 if x else 1), (x+1 if x < 127 else 126)
                    ref[y,x,1] = (int(raw[y,left,1]) + int(raw[y,right,1]) + 1)//2
            s = SensorCorrection({"mode": "phase"}, 128, h)
            out = s.apply(raw)
            np.testing.assert_array_equal(out, ref)
            self.assertEqual(s.fixed, 3*(h-2))
            self.assertEqual(s.delay, 0)
            np.testing.assert_array_equal(out, np.vstack([s.apply(a, stream=True)
                                                        for a in np.split(raw, 3)]))

    def test_phase_no_amplitude_gate(self):
        raw = np.full((16, 128, 3), (17, 90, 42), np.uint8)
        raw[1::2, :, 1] = 36
        raw[1:7:2, ::2, 1] = 123
        raw[2:7:2, 1::2, 1] = 119
        raw[8:] = raw[:8]
        c = make("phase_rows", row_channels="G")
        out = c.apply(raw)
        self.assertTrue(np.all(out[:,:,1] == 63))
        np.testing.assert_array_equal(raw[:,:,::2], out[:,:,::2])
        self.assertEqual((c.fixed,c.adjusted,c.rejected), (12,8,0))
        raw[0, :32] = 230
        out = c.apply(raw)
        self.assertEqual(c.rejected, 1)
        np.testing.assert_array_equal(out[:2], make("phase").apply(raw)[:2])

    def test_height_and_replay(self):
        for h in (0, None, 3, 4.5):
            with self.assertRaises(ValueError):
                SensorCorrection({"mode": "phase"}, 128, h)
        with self.assertRaises(ValueError):
            make("phase").apply(fixture()[0][:10])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "00_sdk.png"
            self.assertIsNone(replay_height(path, None, 64))
            path.with_name("report.json").write_text(json.dumps(dict(rows=64, piece_height=16)))
            self.assertEqual(replay_height(path, None, 64), 16)
            self.assertEqual(replay_height(path, 2, 64), 4)
            with self.assertRaises(ValueError):
                replay_height(path, 3, 64)

    def test_trigger_piece_boundary(self):
        for h in (2, 4, 6, 8, 16, 32):
            pre = (128+h-1)//h
            post = (1920+h-1)//h
            blank = np.zeros((h, 2048, 3), np.uint8)
            a, b = blank.copy(), blank.copy()
            a[-1, 880:886, 2] = b[0, 880:886, 2] = 80
            pieces = [blank]*(lc.SKIP_PIECES+max(8, 3*pre)+5) + [a,b] + [blank]*post
            out = wait_frame(iter(pieces), h)
            self.assertEqual(len(out), (pre+1+post)*h)
            np.testing.assert_array_equal(out[(pre-1)*h:(pre+1)*h], np.vstack([a,b]))

    def test_shift_sign_and_target(self):
        frame = np.zeros((128, 128, 3), np.uint8)
        for x in (20, 54, 89):
            for y in (12, 46, 80):
                cv2.rectangle(frame, (x, y), (x+17, y+22), (150, 150, 150), -1)
        frame[:, :, 2] = np.roll(frame[:, :, 1], (-2, 1), axis=(0, 1))
        frame[:, :, 0] = np.roll(frame[:, :, 1], (1, -2), axis=(0, 1))
        shifts, _ = shifts_from_target(frame, 0, 128)
        np.testing.assert_allclose(shifts["R"], [1, -2], atol=.15)
        np.testing.assert_allclose(shifts["B"], [-2, 1], atol=.15)
        out = make("rgb", shifts={"R": [1, -2], "B": [-2, 1]}).apply(frame)
        np.testing.assert_array_equal(out[:, :, 2], out[:, :, 1])
        np.testing.assert_array_equal(out[:, :, 0], out[:, :, 1])

    def test_validation(self):
        for cfg in (dict(mode="bad"), dict(mode="rgb"),
                    dict(mode="grid", windows=[[1, 41], [64, 96]]),
                    dict(mode="rgb", shifts={"R": [0, 5], "B": [0, 0]})):
            with self.assertRaises(ValueError):
                SensorCorrection(cfg, 128)

    def test_web_switch(self):
        cam = LineCamera()
        cam.width, cam.height, cam.channels = 2048, 8, 3
        bench = CameraBench(cam)
        bench.apply(dict(revision=0, sensor_correction={"mode": "grid_rows"}))
        self.assertEqual(cam.sensor.mode, "grid_rows")
        bench.settle_until = 0
        raw = np.tile(fixture()[0][:8], (1, 16, 1))
        bench._read_block = lambda: raw[::-1]
        preview = bench.preview()
        self.assertEqual(preview["revision"], 1)
        _, saved, corrected = bench.frames[-1]
        np.testing.assert_array_equal(saved[:8, :, ::-1], raw)
        np.testing.assert_array_equal(corrected[:8, :, ::-1], cam.process(raw))

        with self.assertRaises(ValueError):
            bench.apply(dict(revision=1, sensor_correction={"mode": "rgb"}))
        self.assertEqual(bench.revision, 1)
        bench.apply(dict(revision=1, sensor_correction={"mode": "phase_rows"}))
        self.assertEqual(cam.sensor.piece_height, cam.height)
        bench.apply(dict(revision=2, sensor_correction={"mode": "off"}))
        self.assertIsNone(cam.sensor)
