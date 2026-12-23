"""Color encoding for the model input after RGB resizing and padding."""

from dataclasses import dataclass
import math

import cv2
import numpy as np


def model_color_space(value='rgb'):
    """Old YAML files default to RGB."""
    color_space = str(value).lower()
    if color_space not in ('rgb', 'lab'):
        raise ValueError(f'color_space: ожидается rgb или lab, получено {value!r}')
    return color_space


def encode_model_color(rgb, color_space):
    # OpenCV uint8 Lab stores L* in 0..255 and a*, b* with offset 128.
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB) if color_space == 'lab' else rgb


@dataclass(frozen=True)
class ResizeSpec:
    mode: str = 'fit'
    scale: float = 1.0

    def __post_init__(self):
        if self.mode not in ('fit', 'pad', 'fixed_scale'):
            raise ValueError('resize_mode: fit, pad или fixed_scale')
        if (type(self.scale) not in (int, float) or not math.isfinite(self.scale)
                or self.scale <= 0):
            raise ValueError('fixed_scale должен быть конечным числом > 0')
        if self.mode != 'fixed_scale' and self.scale != 1:
            raise ValueError('fixed_scale задаётся только для режима fixed_scale')

    @classmethod
    def from_config(cls, cfg):
        return cls(cfg.get('resize_mode', 'fit'), cfg.get('fixed_scale', 1.0))

    @property
    def cap(self):
        # 0 denotes unlimited upscaling in the C++ interface.
        return 0.0 if self.mode == 'fit' else float(self.scale)

    def dimensions(self, w, h, width, height):
        if min(w, h, width, height) <= 0:
            raise ValueError('Размер изображения должен быть положительным')
        scale = min(width / w, height / h)
        if self.cap:
            scale = min(scale, self.cap)
        return (min(width, max(1, round(w * scale))),
                min(height, max(1, round(h * scale))))


def resize_pad(image, width, height=None, fill=(0, 0, 0), *, spec=ResizeSpec()):
    """Preserve channel order and aspect ratio, centre, never trim oversized grains."""
    width, height = int(width), int(height if height is not None else width)
    h, w = image.shape[:2]
    nw, nh = spec.dimensions(w, h, width, height)
    pixels = image if (nw, nh) == (w, h) else cv2.resize(
        image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((height, width, 3), fill, dtype=np.uint8)
    x, y = (width - nw) // 2, (height - nh) // 2
    canvas[y:y+nh, x:x+nw] = pixels
    return canvas


def detail_mode(value):
    if value not in ('off', 'mild'):
        raise ValueError('detail_mode: off или mild')
    return value


def train_area(value):
    if type(value) is not int or value < 0:
        raise ValueError('train_min_area должно быть целым числом >= 0')
    return value


def enhance_rgb(rgb, mode='off'):
    """Mild luminance sharpening of the interior only, on the final RGB canvas.

    Only use complete 3x3 foreground neighbourhoods. Add the same bounded
    increment to each channel. Preserve black padding and input buffer ownership.
    """
    if detail_mode(mode) == 'off' or min(rgb.shape[:2]) < 3:
        return rgb
    x = rgb.astype(np.int16)
    y = (x[:, :, 0] + 2*x[:, :, 1] + x[:, :, 2] + 2) // 4
    valid = (rgb[:, :, 0] | rgb[:, :, 1] | rgb[:, :, 2]) != 0
    # Separable [1,2,1] blur. No padded or background pixel participates.
    b = y[:, :-2] + 2*y[:, 1:-1] + y[:, 2:]
    local = (b[:-2] + 2*b[1:-1] + b[2:] + 8) // 16
    full = valid[:, :-2] & valid[:, 1:-1] & valid[:, 2:]
    inside = full[:-2] & full[1:-1] & full[2:]
    delta = y[1:-1, 1:-1] - local
    # Suppress weak fluctuations and cap gain at 12 levels per channel.
    delta = np.sign(delta) * np.clip((np.abs(delta) - 2) // 2, 0, 12)
    center = x[1:-1, 1:-1]
    low = -np.minimum(np.minimum(center[:, :, 0], center[:, :, 1]), center[:, :, 2])
    high = 255 - np.maximum(np.maximum(center[:, :, 0], center[:, :, 1]), center[:, :, 2])
    # Avoid turning a dark nonzero pixel into background.
    delta = np.clip(delta, np.maximum(low, high - 254), high)
    center += np.where(inside, delta, 0)[:, :, None]
    return x.astype(np.uint8)
