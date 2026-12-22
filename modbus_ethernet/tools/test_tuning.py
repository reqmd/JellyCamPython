"""Hardware-free capture tests. Build cpp/build/libjelly_phase.so first."""
import unittest
from contextlib import redirect_stdout
from io import StringIO

import numpy as np

from server import line_camera as lc
from server.batch_capture import BatchSettings, GrainBatch
from server.sensor_correction import SensorCorrection


class Native(unittest.TestCase):
    def compare(self, blocks, h, **kwargs):
        cfg = dict(mode="phase_rows", windows=[[0,32],[96,128]], **kwargs)
        a, b = (SensorCorrection(dict(cfg, phase_backend=k), 128, h) for k in ("python", "cpp"))
        for block in blocks:
            orig = block.copy()
            ref = a.apply(block, stream=True)
            out = b.apply(block, stream=True)
            np.testing.assert_array_equal(ref, out)
            np.testing.assert_array_equal(orig, block)
            self.assertEqual((a.fixed, a.adjusted, a.rejected), (b.fixed, b.adjusted, b.rejected))

    def test_inputs(self):
        rng = np.random.default_rng(7)
        for h in (2,4,6,8,12,16,32):
            raw = rng.integers(0,256,(4*h,128,3),np.uint8)
            for x in (0,96):
                raw[:,x:x+32] = rng.integers(84,103,(4*h,32,3),np.uint8)
            raw[::2,0:32] += 17
            raw[::2,96:] += 17
            raw[1,0:10] = 254
            raw[2,96:] = 143
            for channels in ("G", "BGR"):
                self.compare([raw, raw[::-1], *np.split(raw,4)], h, row_channels=channels)
            cfg = dict(mode="phase_rows_rgb", shifts={"B":[-1,0.25], "R":[1,-0.5]})
            a,b = (SensorCorrection(dict(cfg, phase_backend=k, windows=[[0,32],[96,128]]),
                                    128, h) for k in ("python", "cpp"))
            for block in np.split(raw,4):
                np.testing.assert_array_equal(a.apply(block,stream=True), b.apply(block,stream=True))

    def test_rounding(self):
        src = np.full((8,128,3),100,np.uint8)
        src[::2] = [101,103,97]
        src[::2,52:66] = [0,0,255]
        src[1::2,52:66] = [255,255,0]
        self.compare([src,src[::-1]],8)

    def test_reject(self):
        c = SensorCorrection(dict(mode="phase_rows",phase_backend="cpp"),2048,8)
        with self.assertRaises(ValueError):
            c.apply(np.zeros((10,2048,3),np.uint8))
        with self.assertRaises(ValueError):
            SensorCorrection(dict(mode="phase_rows",phase_backend="bad"),2048,8)


class Strips(unittest.TestCase):
    def setUp(self):
        self.batch = GrainBatch(BatchSettings(1,6,64,True,True),0)
        self.rows = np.zeros((40,2048,3), np.uint8)
        self.det = lc.ObjectDetector(self.rows[0].copy(),8)
        self.x = (lc.X0+lc.X1)//2
        self.rows[14:26,self.x:self.x+28] = 180

    def make(self, boxes):
        signals = []
        self.det._object_labels(self.rows,signals)
        return list(self.det._batch_strips(self.rows,boxes,signals,self.batch))

    def test_neighbour(self):
        self.rows[9:14,self.x-80:self.x-40] = 140
        old = list(self.det._batch_strips(self.rows,[(14,26)]))[0][0]
        self.assertEqual(old[0].max(),140)
        (strip,n,g), = self.make([(14,26)])
        np.testing.assert_array_equal(strip,self.rows[8:28])
        self.assertEqual((n,g,self.batch.expanded),(12,1,1))
        self.assertFalse(strip[[0,-1]].any())
        self.batch.add(strip,n,g)
        log = StringIO()
        with redirect_stdout(log):
            self.batch.finish(np.zeros((64,2048,3),np.uint8))
        self.assertIn("22–41",log.getvalue())

    def test_merge_and_skip(self):
        self.rows[2:12,self.x-60:self.x-50] = 156
        self.rows[12:14,self.x-60:self.x-50] = 156
        (strip,n,g), = self.make([(2,12),(14,26)])
        self.assertEqual((len(strip),n,g),(28,22,2))
        self.rows[26:,self.x-40:self.x-12] = 234
        self.assertFalse(self.make([(14,26)]))
        self.assertEqual(self.batch.unsafe,1)

    def test_full_batch(self):
        self.det.batch = self.batch
        self.det.batch_enabled = True
        self.rows[9:14,self.x-80:self.x-40] = 140
        with redirect_stdout(StringIO()):
            frames = [f for b in np.split(np.pad(self.rows,((0,24),(0,0),(0,0))),8)
                      for f in self.det.feed(b)]
        self.assertEqual(len(frames),1)
        self.assertEqual((frames[0][:,self.x-60,0]==140).sum(),5)
        self.assertEqual((frames[0][:,self.x,0]==180).sum(),12)

    def test_config(self):
        self.assertFalse(BatchSettings.from_config(dict(enabled=True),512).guard_edges)
        with self.assertRaises(ValueError):
            BatchSettings.from_config(dict(enabled=True,guard_edges="false"),512)
