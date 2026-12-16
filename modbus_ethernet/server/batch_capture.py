"""Assemble a dataset photo from complete strips of the line-camera image."""

import math
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class BatchSettings:
    expected_grains: int
    min_rows: int
    height: int

    @classmethod
    def from_config(cls, config, height):
        if not isinstance(config, dict):
            raise ValueError("camera.capture_batch: ожидается объект")
        enabled = config.get("enabled", False)
        if type(enabled) is not bool:
            raise ValueError("camera.capture_batch.enabled: ожидается true или false")
        if not enabled:
            return None
        grains = config.get("expected_grains", 20)
        percent = config.get("min_fill_percent", 50)
        if type(grains) is not int or grains < 1:
            raise ValueError("camera.capture_batch.expected_grains: нужно целое число от 1")
        if type(percent) not in (int, float) or not 0 < percent <= 100:
            raise ValueError("camera.capture_batch.min_fill_percent: нужно число больше 0 и не выше 100")
        return cls(grains, math.ceil(height * percent / 100), height)


class GrainBatch:
    GAP = 2

    def __init__(self, settings, first_row):
        self.settings = settings
        self.first_row = first_row
        self.started_at = time.monotonic()
        self.grains = self.occupied = self.used = self.skipped = 0
        self.strips = []
        self.done = False

    def add(self, strip, occupied, grains):
        """Keep the whole strip and leave an even gap before the next one."""
        start = self.used + (self.GAP if self.strips else 0)
        end = start + len(strip)
        if end > self.settings.height:
            if self.occupied >= self.settings.min_rows:
                return "достигнута вместимость кадра"
            self.skipped += 1
            return None
        self.strips.append((start, strip))
        self.used = end
        self.occupied += occupied
        self.grains += grains
        if (self.occupied >= self.settings.min_rows
                and self.grains >= self.settings.expected_grains):
            return "достигнута цель"
        if self.occupied >= self.settings.min_rows and self.used + self.GAP >= self.settings.height:
            return "достигнута вместимость кадра"
        return None

    def progress(self):
        return (f"зёрен {self.grains}/{self.settings.expected_grains}, "
                f"занятых строк {self.occupied}/{self.settings.min_rows} "
                f"из {self.settings.height}"
                + (f", крупных полос пропущено {self.skipped}" if self.skipped else ""))

    def finish(self, frame):
        top = ((len(frame) - self.used) // 2) & ~1
        for start, strip in self.strips:
            frame[top + start:top + start + len(strip)] = strip
        self.strips.clear()
        self.done = True
        return frame
