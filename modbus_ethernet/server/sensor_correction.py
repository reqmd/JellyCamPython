"""Jelly4. Full-width BGR8 rows, chronological order, before WB/CCM."""
import math

import cv2
import numpy as np


MODES = ("off", "grid", "rows", "grid_rows", "rgb", "grid_rgb", "grid_rows_rgb",
         "phase", "phase_rows", "phase_rows_rgb")
WINDOWS = [[448, 512], [1488, 1552]]


def number(v, lo, hi, key):
    if type(v) not in (int, float) or not lo <= v <= hi:
        raise ValueError(f"{key}: ожидается число {lo}…{hi}")
    return float(v)


def check_windows(windows, width):
    if (not isinstance(windows, list) or len(windows) != 2
            or any(not isinstance(w, list) or len(w) != 2 for w in windows)
            or any(type(x) is not int or x % 2 for w in windows for x in w)
            or any(not 0 <= l < r <= width or r-l < 32 for l, r in windows)
            or windows[0][1] > windows[1][0]):
        raise ValueError("windows: два непересекающихся окна [начало, конец) "
                         "с чётными границами, каждое от 32 пикселей")
    return windows


class SensorCorrection:
    def __init__(self, cfg, width, piece_height=None):
        if not isinstance(cfg, dict):
            raise ValueError("ожидается объект с полем mode")
        self.mode = cfg.get("mode", "off")
        if self.mode not in MODES:
            raise ValueError(f"mode: выберите один из {MODES}")
        self.width = width
        self.grid = "grid" in self.mode
        self.phase = self.mode.startswith("phase")
        self.piece_height = piece_height
        if self.phase and (type(piece_height) is not int or piece_height < 2 or piece_height % 2):
            raise ValueError("Для phase нужна чётная высота порции SDK от 2 строк")
        self.rows = "rows" in self.mode
        self.shifts = {}
        self.delay = 0
        self.history = 0
        self.reset()
        self.fixed = self.adjusted = self.rejected = 0
        if self.mode == "off":
            return
        if width % 2:
            raise ValueError("нужна чётная ширина сенсора")
        if self.grid or self.rows:
            self.windows = check_windows(cfg.get("windows", WINDOWS), width)
            if self.grid:
                self.gap = number(cfg.get("grid_gap", -24), -255, -6, "grid_gap")
            self.limit = number(cfg.get("max_offset", 32 if self.phase else 24), 0, 64, "max_offset")
            self.tolerance = number(cfg.get("tolerance", 8), 0, 32, "tolerance")
            self.row_channels = cfg.get("row_channels", "BGR")
            if self.row_channels not in ("BGR", "G"):
                raise ValueError("row_channels: BGR или G")
        if "rgb" in self.mode:
            shifts = cfg.get("shifts")
            for channel, name in [(2, "R"), (0, "B")]:
                pair = shifts.get(name) if isinstance(shifts, dict) else None
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    raise ValueError(f"нужен измеренный shifts.{name} = [dx, dy]")
                self.shifts[channel] = tuple(number(v, -4, 4, name) for v in pair)
            # Even delay preserves parity for downstream per-row calibration.
            ys = [0.] + [dy for dx, dy in self.shifts.values()]
            self.delay = 2 * math.ceil(max(ys) / 2)
            self.history = self.delay - math.floor(min(ys))

    def reset(self):
        self.tail = None

    def _correct_grid(self, src):
        # Two reference windows must agree. Only G is affected in this Jelly4.
        g = cv2.extractChannel(src, 1)
        refs = np.stack([g[:, l:r].reshape(len(g), -1, 2).mean(axis=1)
                         for l, r in self.windows], axis=1)
        gap = refs[:, :, 1] - refs[:, :, 0]
        scale = gap / self.gap
        damaged = ((scale >= .65) & (scale <= 1.4)).all(axis=1)
        damaged &= np.abs(gap[:, 0]-gap[:, 1]) <= self.tolerance
        for y in (0, 1):
            rows = np.flatnonzero(damaged[y::2]) * 2 + y
            if not rows.size:
                continue
            # Y=0: odd X damaged. Y=1: even X damaged.
            clean = g[rows, y::2].astype(np.uint16)
            g[rows, 1+y:-1:2] = (clean[:, :-1]+clean[:, 1:]+1) >> 1
            g[rows, -1 if y == 0 else 0] = clean[:, -1 if y == 0 else 0]
            self.fixed += len(rows)
        result = src.copy()
        cv2.insertChannel(g, result, 1)
        return result

    def _correct_phase(self, src):
        # Each capture starts at Y=0 after chronological reversal. The SDK
        # already duplicates samples at both ends. Never interpolate in time.
        h = self.piece_height
        if len(src) % h:
            raise ValueError(f"phase: нужно целое число порций SDK по {h} строк")
        if h == 2:
            return src
        out = src.copy()
        g = out.reshape(-1, h, self.width, 3)[..., 1]
        for y in (0, 1):
            rows = g[:, 2-y:h-1:2]
            samples = rows[..., y::2].astype(np.uint16)
            rows[..., 1+y:-1:2] = (samples[..., :-1] + samples[..., 1:] + 1) >> 1
            rows[..., -1 if y == 0 else 0] = samples[..., -1 if y == 0 else 0]
        self.fixed += len(src) // h * (h - 2)
        return out

    def _correct_pairs(self, src):
        # One constant offset per row and channel, with opposite signs in
        # a pair. Only use empty, consistent strips. Never average object pixels.
        green = self.row_channels == "G"
        values = cv2.extractChannel(src, 1) if green else src
        levels = []
        ok = np.ones(len(src)//2, dtype=bool)
        for l, r in self.windows:
            strip = values[:, l:r]
            levels.append(cv2.reduce(strip, 1, cv2.REDUCE_AVG, dtype=cv2.CV_64F)[:, 0])
            spread = np.ptp(src[:, l:r, 1], axis=1)
            ok &= (spread[::2] <= 32) & (spread[1::2] <= 32)
        left, right = (v[::2]-v[1::2] for v in levels)
        agree = ((np.abs(left-right) <= self.tolerance)
                 & (np.maximum(np.abs(left), np.abs(right)) <= 2*self.limit))
        ok &= agree if green else agree.all(axis=1)
        self.adjusted += int(ok.sum())
        self.rejected += len(ok)-int(ok.sum())
        offset = np.rint((left+right)*.25).astype(np.int16)
        offset[~ok] = 0
        if not offset.any():
            return src
        shape = (len(src), 1) if green else (len(src), 1, 3)
        delta = np.stack((-offset, offset), axis=1).reshape(shape)
        if len(src) <= 16:
            corrected = cv2.add(values, cv2.repeat(delta, 1, self.width), dtype=cv2.CV_8U)
        else:
            corrected = np.clip(values + delta, 0, 255).astype(np.uint8)
        if not green:
            return corrected
        result = src.copy()
        cv2.insertChannel(corrected, result, 1)
        return result

    def apply(self, piece, *, stream=False):
        if self.mode == "off":
            return piece
        n = len(piece)
        if not n or n % 2 or piece.shape != (n, self.width, 3) or piece.dtype != np.uint8:
            raise ValueError("ожидались пары строк BGR8 на всю ширину сенсора")
        if self.phase:
            piece = self._correct_phase(piece)
        elif self.grid:
            piece = self._correct_grid(piece)
        if self.rows:
            piece = self._correct_pairs(piece)
        if not self.shifts:
            return piece
        start = 0
        if stream and self.history:
            if self.tail is None:
                self.tail = np.repeat(piece[:1], self.history, axis=0)
            piece = np.concatenate((self.tail, piece))
            self.tail = piece[-self.history:].copy()
            start = self.history - self.delay
        result = piece[start:start+n].copy()
        for ch, (dx, dy) in self.shifts.items():
            if dx == dy == 0:
                continue
            # Output(x,y) samples source(x+dx,y+dy), exactly as in jelly_color_trial.
            matrix = np.float32([[1, 0, dx], [0, 1, start+dy]])
            shifted = cv2.warpAffine(cv2.extractChannel(piece, ch), matrix, (self.width, n),
                                     flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                     borderMode=cv2.BORDER_REPLICATE)
            cv2.insertChannel(shifted, result, ch)
        return result
