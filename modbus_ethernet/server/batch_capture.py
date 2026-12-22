"""Assemble a dataset photo from complete strips of the line-camera image."""

import math
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class BatchSettings:
    expected_grains: int
    min_rows: int
    height: int
    guard_edges: bool = False
    trace_strips: bool = False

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
        guard = config.get("guard_edges", False)
        trace = config.get("trace_strips", False)
        if type(guard) is not bool or type(trace) is not bool:
            raise ValueError("camera.capture_batch.guard_edges и trace_strips ожидают true или false")
        return cls(grains, math.ceil(height * percent / 100), height, guard, trace)


class GrainBatch:
    GAP = 2

    def __init__(self, settings, first_row):
        self.settings = settings
        self.first_row = first_row
        self.started_at = time.monotonic()
        self.grains = self.occupied = self.used = self.skipped = 0
        self.unsafe = self.expanded = 0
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
                + (f", крупных полос пропущено {self.skipped}" if self.skipped else "")
                + (f", полос расширено {self.expanded}, отброшено по краю {self.unsafe}"
                   if self.settings.guard_edges else ""))

    def finish(self, frame):
        top = ((len(frame) - self.used) // 2) & ~1
        for start, strip in self.strips:
            frame[top + start:top + start + len(strip)] = strip
        if self.settings.trace_strips:
            spans = " ".join(f"{top+i}–{top+i+len(s)-1}" for i,s in self.strips)
            print(f"  камера: полосы накопления Y (от 0, включительно) {spans}")
        self.strips.clear()
        self.done = True
        return frame
