"""Grain classifier input only. Never change detector geometry or valve timing."""
from dataclasses import dataclass

import cv2
import numpy as np


# Numeric IDs are shared with jelly_cut_refine.
MODES = ('off', 'red_delta', 'mask', 'noblue', 'erode')


@dataclass(frozen=True)
class CropCorrection:
    mode: str = 'off'
    red_delta: int = 55
    red_threshold: int = 96
    min_pixels: int = 10

    @classmethod
    def parse(cls, options):
        if not isinstance(options, dict):
            raise ValueError('processing.crop_correction: ожидается объект')
        unknown = set(options) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f'processing.crop_correction: лишние параметры {unknown}')
        spec = cls(**options)
        if spec.mode not in MODES:
            raise ValueError(f'processing.crop_correction.mode: допустимы {MODES}')
        for key, lo, hi in [('red_delta', 0, 254), ('red_threshold', 0, 254),
                            ('min_pixels', 1, 65536)]:
            value = getattr(spec, key)
            if type(value) is not int or not lo <= value <= hi:
                raise ValueError(f'processing.crop_correction.{key}: целое {lo}..{hi}')
        return spec

    def apply(self, crop, x0, background):
        """BGR component, absolute left column and matching full-width BGR profile."""
        if self.mode == 'off':
            return crop
        b, g, r = cv2.split(crop)
        if self.mode == 'noblue':
            keep = (b <= np.maximum(g, r)).astype(np.uint8)
        elif self.mode == 'erode':
            keep = cv2.erode(((b | g | r) != 0).astype(np.uint8), None,
                             borderType=cv2.BORDER_CONSTANT, borderValue=0)
        else:
            threshold = self.red_threshold
            if self.mode == 'red_delta':
                right = x0 + crop.shape[1]
                if background is None or x0 < 0 or right > len(background):
                    raise ValueError('red_delta: нет фона в координатах вырезки')
                threshold = background[x0:right, 2].astype(np.int16) + self.red_delta
            seed = (r > threshold).astype(np.uint8)
            contours, _ = cv2.findContours(seed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            keep = cv2.drawContours(np.zeros_like(seed), contours, -1, 1, cv2.FILLED)
            if cv2.countNonZero(keep) < self.min_pixels:
                return crop
        out = cv2.copyTo(crop, keep)
        return out if out.any() else crop


def class0_rule(classes, value):
    """None preserves argmax, including its tie handling for any class order."""
    if value is None:
        return None
    if type(value) not in (int, float) or not 0 < value < 1:
        raise ValueError('sorting.class0_threshold: число между 0 и 1 или null')
    if sorted(classes) != ['0', '1']:
        raise ValueError('sorting.class0_threshold: нужны только классы 0 и 1')
    return classes.index('0'), value


def choose_class(logits, rule):
    if rule is not None and (logits.size != 2 or not np.isfinite(logits).all()):
        raise ValueError('class0_threshold: ожидаются два конечных логита')
    e = np.exp(logits - logits.max())
    total = e.sum()
    if rule is None:
        idx = int(np.argmax(logits))
    else:
        zero, threshold = rule
        idx = zero if e[zero] / total >= threshold else 1 - zero
    # min_confidence still checks the score of the selected class.
    return idx, float(e[idx] / total)
