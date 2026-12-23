"""Experimental independent line-scan tracking for line_camera.py.

Use make_stream_detector(ObjectDetector, globals()) in LineCamera._detector.
Capture mode delegates to the original detector. Sorting uses full-resolution
background subtraction, row runs, and local morphology on completed tracks.
"""
import math
from dataclasses import dataclass, field
from time import monotonic_ns, perf_counter_ns, thread_time_ns

import cv2
import numpy as np


@dataclass
class _Track:
    ident: int
    lo: int
    last: int
    x0: int
    x1: int
    area: int = 0
    runs: list = field(default_factory=list)
    frontier: list = field(default_factory=list)
    new_frontier: list = field(default_factory=list)
    invalid: bool = False


class _Tracker:
    def __init__(self, gap, link, min_run, max_rows, use_spatial_index=True):
        self.gap = max(1, gap)
        self.link = max(0, link)
        self.min_run = max(1, min_run)
        self.max_rows = max(1, max_rows)
        self.active = []
        self.next_id = 0
        self.merged = 0  # диагностический счётчик, не влияет на связывание
        self.use_spatial_index = bool(use_spatial_index)
        self.indexed_rows = 0
        self.linear_rows = 0
        self.index_candidates = 0
        self.linear_candidates = 0

    def reset(self):
        n = len(self.active)
        self.active.clear()
        return n

    def _near(self, a, b, intervals):
        return any(a <= d + self.link and c <= b + self.link
                   for c, d in intervals)

    def _merge(self, a, b):
        a.lo = min(a.lo, b.lo)
        a.last = max(a.last, b.last)
        a.x0, a.x1 = min(a.x0, b.x0), max(a.x1, b.x1)
        a.area += b.area
        a.frontier.extend(b.frontier)
        a.new_frontier.extend(b.new_frontier)
        a.invalid = a.invalid or b.invalid
        if a.invalid:
            a.runs.clear()
        else:
            a.runs.extend(b.runs)
        self.active.remove(b)
        self.merged += 1

    def step(self, row, intervals, profile=None):
        """Match raw horizontal runs, preserving the original merge order.

        When many tracks or groups exist, use a conservative spatial index.
        Track lifetime X bounds are a *superset* of all frontier intervals,
        so it cannot exclude a real match. The exact `_near` test and the
        original active-list order still decide every association.
        """
        stage_t0 = perf_counter_ns() if profile is not None else 0
        active_before = len(self.active)
        groups = []
        for a, b in intervals:
            if b - a < self.min_run:
                continue
            if groups and a <= groups[-1][1] + self.link:
                groups[-1][1] = b
                groups[-1][2].append((a, b))
            else:
                groups.append([a, b, [(a, b)]])

        if profile is not None:
            profile['groups'] = len(groups)
            profile['active_before'] = active_before
            profile['group_ns'] = perf_counter_ns() - stage_t0
            stage_t0 = perf_counter_ns()

        for t in self.active:
            t.new_frontier.clear()

        indexed = self.use_spatial_index and len(self.active) + len(groups) >= 24
        if indexed:
            self.indexed_rows += 1
            bucket_width = 64
            buckets = {}
            indexed_span = {}
            alive = {t.ident: t for t in self.active}
            order = {t.ident: i for i, t in enumerate(self.active)}
            next_order = len(order)

            def index_track(t):
                # Include the link distance. Expanding track bounds must
                # update buckets immediately for later groups on this row.
                a_bin = (t.x0 - self.link) // bucket_width
                b_bin = (t.x1 + self.link) // bucket_width
                existing = indexed_span.setdefault(t.ident, set())
                for k in range(a_bin, b_bin+1):
                    if k not in existing:
                        buckets.setdefault(k, []).append(t)
                        existing.add(k)

            for t in self.active:
                index_track(t)
        else:
            self.linear_rows += 1

        if profile is not None:
            profile['prepare_ns'] = perf_counter_ns() - stage_t0
            profile['indexed'] = indexed
            profile['merged_before'] = self.merged
            profile.update(candidate_ns=0, near_ns=0, associate_ns=0,
                           update_ns=0, candidates=0, matches=0)

        for a, b, raw in groups:
            if profile is not None:
                stage_t0 = perf_counter_ns()
            if indexed:
                ids = set()
                for k in range(a // bucket_width, b // bucket_width + 1):
                    for candidate in buckets.get(k, ()):
                        if candidate.ident in alive:
                            ids.add(candidate.ident)
                candidates = [alive[k] for k in sorted(ids, key=order.__getitem__)]
                self.index_candidates += len(candidates)
            else:
                candidates = self.active
                self.linear_candidates += len(candidates)
            if profile is not None:
                profile['candidate_ns'] += perf_counter_ns() - stage_t0
                profile['candidates'] += len(candidates)
                stage_t0 = perf_counter_ns()
            matches = [t for t in candidates
                       if self._near(a, b, t.frontier)
                       or self._near(a, b, t.new_frontier)]
            if profile is not None:
                profile['near_ns'] += perf_counter_ns() - stage_t0
                profile['matches'] += len(matches)
                stage_t0 = perf_counter_ns()
            if matches:
                t = matches[0]
                for other in matches[1:]:
                    self._merge(t, other)
                    if indexed:
                        alive.pop(other.ident, None)
            else:
                self.next_id += 1
                t = _Track(self.next_id, row, row, a, b)
                self.active.append(t)
                if indexed:
                    alive[t.ident] = t
                    order[t.ident] = next_order
                    next_order += 1
            if profile is not None:
                profile['associate_ns'] += perf_counter_ns() - stage_t0
                stage_t0 = perf_counter_ns()
            t.x0, t.x1 = min(t.x0, a), max(t.x1, b)
            t.new_frontier.append((a, b))
            t.area += sum(d - c for c, d in raw)
            if row - t.lo + 1 > self.max_rows:
                t.invalid = True
                t.runs.clear()
            if not t.invalid:
                t.runs.extend((row, c, d) for c, d in raw)
            if indexed:
                index_track(t)
            if profile is not None:
                profile['update_ns'] += perf_counter_ns() - stage_t0

        if profile is not None:
            stage_t0 = perf_counter_ns()
        done, keep = [], []
        for t in self.active:
            if t.new_frontier:
                t.frontier = t.new_frontier[:]
                t.last = row
            if row - t.last >= self.gap:
                done.append(t)
            else:
                keep.append(t)
        self.active = keep
        if profile is not None:
            profile['finish_ns'] = perf_counter_ns() - stage_t0
            profile['active_after'] = len(keep)
            profile['finished'] = len(done)
            profile['merged'] = self.merged - profile.get('merged_before', self.merged)
        return done


def set_center_time(obj, center_row, row_time):
    """Map a fractional component centroid using the actual adjacent row times."""
    row = int(center_row)
    fraction = center_row - row
    stamp = row_time(row)
    if stamp is not None and fraction:
        after = row_time(row + 1)
        stamp = None if after is None else stamp + fraction * (after - stamp)
    obj['center_row'] = center_row
    obj['t_center'] = stamp


def make_stream_detector(base, cfg):
    """Return a subclass, using the calling module's actual configuration."""
    x0, x1 = int(cfg['X0']), int(cfg['X1'])
    gap = int(cfg['GAP_ROWS'])
    min_rows, min_area = int(cfg['MIN_ROWS']), int(cfg['MIN_AREA'])
    threshold = int(cfg['TH'])
    edge = int(cfg['EDGE_OLD'])
    median_kernel = int(cfg['MEDIAN_KERNEL'])
    correction = cfg.get('CROP_CORRECTION')
    refine = correction is not None and correction.mode != 'off'
    cut_backend = str(cfg.get('CUT_BACKEND', 'python')).lower()
    if cut_backend not in ('python', 'cpp'):
        raise ValueError("processing.cut_backend: задайте python или cpp")
    center_timing = bool(cfg.get('CENTER_VALVE_TIMING', False))
    if cut_backend == 'cpp':
        from .backends.cpp_cut_backend import CppCut
        cpp_cut = CppCut(with_centroids=center_timing, correction=correction,
                         prepare_npu=bool(cfg.get('CUT_PREPARE_NPU', False)))
    else:
        cpp_cut = None
    col_step = int(cfg['COL_STEP'])
    touch_pixels = int(cfg['TOUCH_PIXELS'])
    row_median = cfg['_row_median']
    close_k, open_k = int(cfg['CLOSE_K']), int(cfg['OPEN_K'])
    # Conservative horizontal association: CLOSE may join nearby fragments.
    # Can be overridden in line_camera.py for an A/B test.
    link = int(cfg.get('STREAM_LINK_X', close_k - 1))
    min_run = int(cfg.get('STREAM_MIN_RUN', 3))
    track_prefilter = bool(cfg.get('STREAM_TRACK_PREFILTER', False))
    snapshot_band = bool(cfg.get('STREAM_SNAPSHOT_BAND', False))
    tracker_index = bool(cfg.get('STREAM_TRACK_INDEX', False))
    capture_blocks = int(cfg.get('MASK_CAPTURE_BLOCKS', 0))
    capture_dir = cfg.get('MASK_CAPTURE_DIR', 'mask_captures')
    detection_backend = cfg.get('DETECTION_BACKEND', 'python')
    if detection_backend not in ('python', 'cpp'):
        raise ValueError('processing.detection_backend: задайте python или cpp')
    tracker_batch = bool(cfg.get('STREAM_TRACKER_BATCH', False))
    tracker_backend = str(cfg.get('TRACKER_BACKEND', 'python')).lower()
    if tracker_backend not in ('python', 'cpp'):
        raise ValueError('processing.tracker_backend: задайте python или cpp')
    stream_warn_ns = (int(cfg.get('STREAM_WARN_MS', 5.0) * 1e6)
                      if cfg.get('PIPELINE_TIMING', False) else 0)
    camera_rows_per_sec = float(cfg.get('ROWS_PER_SEC', 0))
    max_assembly_ms = float(cfg.get('STREAM_MAX_ASSEMBLY_MS', 0))
    if not math.isfinite(max_assembly_ms) or max_assembly_ms < 0:
        raise ValueError('processing.max_track_assembly_ms: задайте конечное число >= 0')
    assembly_limit_rows = None
    if max_assembly_ms:
        if not math.isfinite(camera_rows_per_sec) or camera_rows_per_sec <= 0:
            raise ValueError('для лимита сбора нужна положительная частота строк')
        # The first row has zero elapsed time. Include it in the span.
        rows = max_assembly_ms * (camera_rows_per_sec / 1000)
        if math.isfinite(rows):
            assembly_limit_rows = math.floor(rows) + 1
    # OPEN + CLOSE have a finite spatial support. Give the mask a zero halo.
    halo = 2 * (open_k // 2 + close_k // 2)

    class StreamingObjectDetector(base):
        def __init__(self, full_bg, piece_rows, bg_rows=None):
            super().__init__(full_bg, piece_rows, bg_rows)
            self.native_detection = None
            if detection_backend == 'cpp':
                from .backends.cpp_detection_backend import NativeDetection
                self.native_detection = NativeDetection()
            tracker_type = _Tracker
            if tracker_backend == 'cpp':
                from .backends.cpp_tracker_backend import CppTracker
                tracker_type = CppTracker
            self._max_track_rows = self.buf_pieces * self.H - 2 * halo - self.H
            self.stream_assembly_limit_rows = None
            if assembly_limit_rows is not None and assembly_limit_rows <= self._max_track_rows:
                self._max_track_rows = assembly_limit_rows
                self.stream_assembly_limit_rows = assembly_limit_rows
            self._tracker = tracker_type(gap, link, min_run, self._max_track_rows,
                                         use_spatial_index=tracker_index)
            self._stream_mode = False
            self._current_track = None
            self._stream_bg_src = None
            self.stream_finished = 0
            import threading
            self._stream_counts_lock = threading.Lock()
            self.stream_emitted = 0
            self.stream_invalid = 0
            self.stream_assembly_skipped = 0
            self.stream_prefilter_area = 0
            self.stream_prefilter_edge = 0
            self.stream_resets = 0
            self.stream_empty = 0
            self._cut_cpp_errors = 0
            self.stream_mask_ns = 0
            self.stream_track_ns = 0
            self.stream_pieces = 0
            self.stream_mask_max_ns = 0
            self.stream_track_max_ns = 0
            self.stream_onrun_n = 0
            self.stream_onrun_sum_ns = 0
            self.stream_onrun_max_ns = 0
            self._stream_busy_rows = 0
            self._stream_bg_warned = False
            self._mask_capture = None

        def reset_stream(self):
            if self._mask_capture is not None:
                self._mask_capture.mark_reset()
            self.stream_resets += self._tracker.reset()
            self._current_track = None
            self._stream_busy_rows = 0
            self._stream_bg_warned = False

        def note_gap(self):
            self.reset_stream()
            super().note_gap()

        def _change_mode(self, mode):
            if not mode and self._mask_capture is not None:
                self._mask_capture.finish()
            self.reset_stream()
            # An object crossing a mode change is deliberately discarded.
            self.run_lo = self.run_hi = None
            self.run_px = self.gap = 0
            self.run_edge = False
            self.pending.clear()
            self.busy_streak = 0
            self._stream_mode = mode
            self._stream_bg_src = None
            if mode:
                if tracker_backend == 'cpp':
                    feed_mode = 'block' if tracker_batch and self.H <= 256 else 'row'
                    print(f'  STREAM: TRACKER_FEED={feed_mode} | строк в блоке={self.H}', flush=True)
                if capture_blocks:
                    from .stream_mask_capture import MaskCapture
                    self._mask_capture = MaskCapture(
                        capture_dir, capture_blocks, x0=x0, x1=x1, gap=gap,
                        link=link, min_run=min_run,
                        max_rows=self._max_track_rows,
                        index=tracker_index)
                    print(f'  STREAM запись масок: до {capture_blocks} порций '
                          f'в {self._mask_capture.path}',flush=True)
                print(f"  камера: STREAM tracking ON, GAP={gap}, "
                      f"LINK_X={link}, MIN_RUN={min_run}, DETECTION={detection_backend}, TRACKER={tracker_backend}, CUT={cut_backend}", flush=True)
                if self.stream_assembly_limit_rows is not None:
                    print(f"  STREAM: лимит сбора {max_assembly_ms:g} мс "
                          f"({self._max_track_rows} строк при {camera_rows_per_sec:g} строк/с)",
                          flush=True)

        def feed(self, piece, t_end=None, lag=0.0):
            mode = not self.frames_enabled
            if mode != self._stream_mode:
                self._change_mode(mode)
            if not mode:
                return super().feed(piece, t_end, lag)

            # Exact full-resolution mask: same arithmetic as old extract_objects.
            t0 = perf_counter_ns()
            if self._stream_bg_src is not self.full_bg:
                self._stream_bg_src = self.full_bg
                self._stream_bg = self.full_bg[x0:x1].astype(np.int16)
            if self.native_detection:
                hit, touched, dense, occupied = self.native_detection.mask(
                    piece, self._stream_bg, x0, threshold, col_step, touch_pixels)
            else:
                d = piece[:, x0:x1].astype(np.int16) - self._stream_bg
                d -= row_median(d[:, ::8])
                np.abs(d, out=d)
                hit = np.maximum(np.maximum(d[..., 0], d[..., 1]), d[..., 2]) > threshold
                touched = hit[:, ::col_step].sum(axis=1) * col_step >= touch_pixels
                occupied = bool(hit.any())
            rec = getattr(self, '_diag_rec', None)
            entry = getattr(self, '_diag_entry', None)
            if rec is not None and entry is not None:
                try:
                    rec.mask(entry, hit)
                except Exception as e:
                    rec.error(e)
            # Maintain the original history (including timestamps) so capture
            # mode and the existing time-to-valve contract remain unchanged.
            base_row = self.total
            self._store_piece(piece, touched, t_end, lag)
            if not occupied:
                self.idle += 1
            elapsed_mask_ns = perf_counter_ns() - t0
            self.stream_mask_ns += elapsed_mask_ns
            self.stream_mask_max_ns = max(self.stream_mask_max_ns, elapsed_mask_ns)
            self.stream_pieces += 1
            if self._mask_capture is not None and not self._mask_capture.finished:
                try:
                    self._mask_capture.add(hit, base_row)
                except Exception as exc:
                    print(f'  STREAM запись масок остановлена: {exc!r}',flush=True)
                    self._mask_capture.finished = True
            if not occupied and not self._tracker.active:
                self._stream_busy_rows = 0
                return []

            # Do not learn a new background from a dense product stream.
            # Warn once if almost the entire band stays foreground for a while.
            track_t0 = perf_counter_ns()
            track_start_mono_ns = monotonic_ns() if stream_warn_ns else 0
            track_cpu_start_ns = thread_time_ns() if stream_warn_ns else 0
            active_before = len(self._tracker.active) if stream_warn_ns else 0
            finished_before = self.stream_finished if stream_warn_ns else 0
            indexed_before = self._tracker.indexed_rows if stream_warn_ns else 0
            if not self.native_detection:
                dense = hit.mean(axis=1) > .75
            for is_dense in dense:
                self._stream_busy_rows = (self._stream_busy_rows + 1
                                          if is_dense else 0)
            if (self._stream_busy_rows > self.buf_pieces * self.H
                    and not self._stream_bg_warned):
                self._stream_bg_warned = True
                print('  камера: STREAM: длительно занята почти вся полоса; '
                      'проверьте фон на пустой ленте', flush=True)

            if tracker_backend == 'cpp':
                # The native feed accepts up to 256 rows. History already
                # contains the whole block, so both paths use the same pixels
                # and row timestamps for each completed track.
                if tracker_batch and 0 < len(hit) <= 256:
                    feed_start_ns = perf_counter_ns()
                    completed = self._tracker.feed(hit, base_row, x0, _Track)
                    self.stream_track_ns += perf_counter_ns() - feed_start_ns
                    self._emit_tracks(completed)
                else:
                    for i in range(hit.shape[0]):
                        row_start_ns = perf_counter_ns()
                        completed = self._tracker.feed(hit[i:i+1], base_row+i, x0, _Track)
                        self.stream_track_ns += perf_counter_ns() - row_start_ns
                        self._emit_tracks(completed)
                track_ns = perf_counter_ns() - track_t0
                self.stream_track_max_ns = max(self.stream_track_max_ns, track_ns)
                if stream_warn_ns and track_ns > stream_warn_ns:
                    print(f'  STREAM TRACK ДОЛГО: row0={base_row} '
                          f'track_ms={track_ns/1e6:.2f} '
                          f'cpu_ms={(thread_time_ns()-track_cpu_start_ns)/1e6:.2f} '
                          f'active={active_before}->{len(self._tracker.active)} '
                          f'finished={self.stream_finished-finished_before}',flush=True)
                return []

            # Find transitions for all rows at once. No Python loop over pixels.
            padded = np.pad(hit, ((0, 0), (1, 1)), constant_values=False)
            changes = padded[:, 1:] != padded[:, :-1]
            piece_track_ns = perf_counter_ns() - track_t0
            setup_track_ns = piece_track_ns
            self.stream_track_ns += piece_track_ns
            row_profiles = [] if stream_warn_ns else None
            for i, transitions in enumerate(changes):
                t0 = perf_counter_ns()
                row_cpu_t0 = thread_time_ns() if row_profiles is not None else 0
                ends = np.flatnonzero(transitions) + x0
                intervals = zip(ends[::2].tolist(), ends[1::2].tolist())
                row_profile = None
                if row_profiles is not None:
                    row_profile = dict(row=base_row + i, raw_runs=len(ends)//2,
                                       transition_ns=perf_counter_ns() - t0)
                completed = self._tracker.step(base_row + i, intervals,
                                               profile=row_profile)
                row_track_ns = perf_counter_ns() - t0
                if row_profile is not None:
                    row_profile['row_ns'] = row_track_ns
                    row_profile['row_cpu_ns'] = thread_time_ns() - row_cpu_t0
                    row_profiles.append(row_profile)
                self.stream_track_ns += row_track_ns
                piece_track_ns += row_track_ns
                self._emit_tracks(completed)
            self.stream_track_max_ns = max(self.stream_track_max_ns, piece_track_ns)
            if stream_warn_ns and piece_track_ns >= stream_warn_ns and row_profiles:
                track_end_mono_ns = monotonic_ns()
                track_cpu_ns = thread_time_ns() - track_cpu_start_ns
                worst = max(row_profiles, key=lambda r: r['row_ns'])
                row_ms = ','.join(f"{r['row_ns']/1e6:.2f}" for r in row_profiles)
                stage_ms = ' '.join(
                    f'{name}={sum(r[name] for r in row_profiles)/1e6:.2f}'
                    for name in ('transition_ns', 'group_ns', 'prepare_ns',
                                 'candidate_ns', 'near_ns', 'associate_ns',
                                 'update_ns', 'finish_ns'))
                print(f"  STREAM TRACK ДОЛГО: row0={base_row} "
                      f"track_ms={piece_track_ns/1e6:.2f} "
                      f"setup_ms={setup_track_ns/1e6:.2f} "
                      f"steps_ms={(piece_track_ns-setup_track_ns)/1e6:.2f} "
                      f"cpu_ms={track_cpu_ns/1e6:.2f} "
                      f"raw_runs={int(np.count_nonzero(changes))//2} "
                      f"active={active_before}->{len(self._tracker.active)} "
                      f"finished={self.stream_finished-finished_before} "
                      f"indexed_rows={self._tracker.indexed_rows-indexed_before} "
                      f"mono_start_ns={track_start_mono_ns} "
                      f"mono_end_ns={track_end_mono_ns}")
                print(f"  STREAM TRACK ЭТАПЫ: row_ms=[{row_ms}] "
                      f"{stage_ms} "
                      f"worst_row={worst['row']} "
                      f"worst_row_cpu_ms={worst['row_cpu_ns']/1e6:.2f} "
                      f"worst_runs={worst['raw_runs']} "
                      f"worst_groups={worst['groups']} "
                      f"worst_active={worst['active_before']}->{worst['active_after']} "
                      f"worst_candidates={worst['candidates']} "
                      f"worst_matches={worst['matches']} "
                      f"worst_merged={worst['merged']} "
                      f"worst_finished={worst['finished']} "
                      f"worst_indexed={worst['indexed']}")
            return []

        def _emit_tracks(self, completed):
            for track in completed:
                self.stream_finished += 1
                span = track.last - track.lo + 1
                if track.invalid or span < min_rows:
                    over_limit = (self.stream_assembly_limit_rows is not None
                                  and span > self.stream_assembly_limit_rows)
                    with self._stream_counts_lock:
                        self.rejected += 1
                        self.stream_invalid += 1
                        if over_limit:
                            self.stream_assembly_skipped += 1
                    reason = 'too_long' if track.invalid else 'short'
                    self._diag_track(track, 'assembly_limit' if over_limit else reason)
                    continue
                if track_prefilter:
                    # OPEN is anti-extensive. CLOSE with a symmetric flat
                    # kernel stays within the raw mask bounding rectangle
                    # (the mask has a zero halo). Consequently no output
                    # component can exceed this *bounding box area*.
                    # Do NOT use raw pixel count: CLOSE may fill holes.
                    max_area = (track.x1 - track.x0) * (track.last - track.lo + 1)
                    if max_area < min_area:
                        self.stream_prefilter_area += 1
                        with self._stream_counts_lock:
                            self.stream_empty += 1
                            self.rejected += 1
                        self._diag_track(track, 'prefilter_area', max_area=max_area)
                        continue
                    # If the ENTIRE raw bounding box is within the
                    # forbidden side strip, no post-morph component can
                    # pass the unchanged edge test either.
                    if track.x1 <= x0 + edge or track.x0 >= x1 - edge:
                        self.stream_prefilter_edge += 1
                        with self._stream_counts_lock:
                            self.stream_empty += 1
                            self.rejected += 1
                        self._diag_track(track, 'prefilter_edge')
                        continue
                if self.on_run is not None:
                    self._current_track = track
                    onrun_start_ns = perf_counter_ns()
                    try:
                        self.on_run(track.lo, track.last + 1)
                    finally:
                        onrun_ns = perf_counter_ns() - onrun_start_ns
                        self.stream_onrun_n += 1
                        self.stream_onrun_sum_ns += onrun_ns
                        self.stream_onrun_max_ns = max(self.stream_onrun_max_ns,
                                                       onrun_ns)
                        self._current_track = None

        def _diag_track(self, track, reason, **extra):
            rec = getattr(self, '_diag_rec', None)
            entry = getattr(self, '_diag_entry', None)
            if rec is not None and entry is not None:
                try:
                    rec.track(entry, dict(track_id=track.ident, row0=track.lo,
                        row1=track.last+1, x0=track.x0, x1=track.x1,
                        raw_area=track.area, reason=reason, **extra))
                except Exception as e:
                    rec.error(e)

        def snapshot_track(self, lo, hi):
            """Own real RGB rows and capture times before history advances.

            Called in the detector thread, while `_current_track` refers to
            the completed TRACK. Cropping itself can happen on another thread.
            """
            track = self._current_track
            if track is None:
                return None
            if lo < self._history_first or hi > self.total:
                with self._stream_counts_lock:
                    self.rejected += 1
                    self.stream_invalid += 1
                self._diag_track(track, 'history_missing')
                return None
            left, right = max(x0, track.x0 - halo), min(x1, track.x1 + halo)
            offset = left if snapshot_band else 0
            rows = (self._rows_band(lo, hi-lo, left, right)
                    if snapshot_band else self._rows(lo, hi-lo))
            return dict(track=track, lo=lo, hi=hi, x_offset=offset,
                        rows=rows,
                        # Rebuilding the background replaces the full array.
                        # Hold this version until the async worker finishes.
                        crop_bg=self.full_bg if refine and correction.mode == 'red_delta' else None,
                        timings=(self._snapshot_timings(lo, hi) if snapshot_band
                                 else tuple((self.row_time(r), self.row_lag(r))
                                            for r in range(lo, hi))),
                        diag_rec=getattr(self, '_diag_rec', None),
                        diag_entry=getattr(self, '_diag_entry', None))

        def extract_objects(self, lo, hi):
            track = self._current_track
            if track is None:
                return super().extract_objects(lo, hi)
            snap = self.snapshot_track(lo, hi)
            if snap is None:
                return [], 0
            return self.extract_snapshot(snap)

        def extract_snapshot(self, snap):
            """Pure crop over an immutable snapshot, safe in a worker thread.

            Do not refer to current TRACK, camera history, or current diagnostic
            piece: those change while the detector reads new camera blocks.
            """
            track = snap['track']
            lo, hi = snap['lo'], snap['hi']
            left, right = max(x0, track.x0 - halo), min(x1, track.x1 + halo)
            timings = snap['timings']
            if center_timing:
                def row_time(row):
                    return timings[row-lo][0]

            if cpp_cut is not None and snap['diag_rec'] is None:
                npu_size = snap.get('npu_size')
                image_key = 'npu_input' if npu_size is not None else 'crop'
                try:
                    items, at_edge, invalid, profile = cpp_cut.extract(
                        snap, left=left, right=right, halo=halo, x0=x0, x1=x1,
                        edge=edge, min_area=min_area, median_kernel=median_kernel,
                        open_kernel=open_k, close_kernel=close_k, npu_size=npu_size)
                except Exception as exc:
                    with self._stream_counts_lock:
                        self._cut_cpp_errors += 1
                        errors = self._cut_cpp_errors
                    if errors <= 3:
                        print(f'  камера: C++ вырезание: {exc!r}; '
                              'резервная Python-вырезка', flush=True)
                else:
                    metadata_start_ns = perf_counter_ns()
                    found = []
                    post_areas = profile.pop('post_areas', None)
                    for a, b, r0, r1, area, image, *center in items:
                        t_front, lag = timings[r0-lo]
                        t_last, _ = timings[r1-1-lo]
                        obj = dict(x0=a,x1=b,row0=r0,row1=r1,
                                   area=area,t_front=t_front,
                                   t_last=t_last,cam_lag_ms=lag,
                                   track_id=track.ident,
                                   track_row0=track.lo,
                                   track_row1=track.last+1,
                                   camera_rows_per_sec=camera_rows_per_sec)
                        obj[image_key] = image
                        if post_areas is not None:
                            obj['post_area'] = post_areas[len(found)]
                        if center_timing:
                            set_center_time(obj, center[0], row_time)
                        found.append(obj)
                    with self._stream_counts_lock:
                        self.stream_invalid += invalid
                        self.stream_emitted += len(found)
                        if not found:
                            self.stream_empty += 1
                            self.rejected += 1
                    profile['bridge_metadata_ms'] = (
                        perf_counter_ns()-metadata_start_ns)/1e6
                    snap['cut_profile'] = profile
                    return found, at_edge
            start = lo - halo
            stop = hi + halo
            profile_t0 = perf_counter_ns()
            mask = np.zeros((stop-start, right-left), np.uint8)
            for row, a, b in track.runs:
                mask[row-start, a-left:b-left] = 255
            profile_t1 = perf_counter_ns()
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.ker_open)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.ker_close)
            profile_t2 = perf_counter_ns()
            n, lab, st, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
            profile_t3 = perf_counter_ns()
            found, at_edge = [], 0
            rec, entry = snap['diag_rec'], snap['diag_entry']
            diagnostic = rec is not None and entry is not None
            components = [] if diagnostic else None
            rows = snap['rows']
            for i in range(1, n):
                x, y, w, h, area = (int(v) for v in st[i])
                a, b = left+x, left+x+w
                r0, r1 = start+y, start+y+h
                component = None
                if diagnostic:
                    component = dict(x0=a,x1=b,row0=r0,row1=r1,area=area,reason='emitted')
                    components.append(component)
                if area < min_area:
                    if component is not None: component['reason'] = 'area'
                    continue
                if a < x0+edge or b > x1-edge:
                    at_edge += 1
                    if component is not None: component['reason'] = 'edge'
                    continue
                if r0 < lo or r1 > hi:
                    with self._stream_counts_lock:
                        self.stream_invalid += 1
                    if component is not None: component['reason'] = 'outside_rows'
                    continue
                offset = snap.get('x_offset', 0)
                roi = rows[r0-lo:r1-lo, a-offset:b-offset]
                if median_kernel > 1:
                    roi = cv2.medianBlur(roi, median_kernel)
                if area == w * h:
                    crop = roi if median_kernel > 1 else roi.copy()
                else:
                    # With one foreground label the binary mask already isolates it.
                    if n == 2:
                        component_mask = mask[y:y+h, x:x+w]
                    else:
                        component_mask = (lab[y:y+h, x:x+w] == i).astype(np.uint8)
                    contours, _ = cv2.findContours(component_mask, cv2.RETR_EXTERNAL,
                                                   cv2.CHAIN_APPROX_SIMPLE)
                    filled = np.zeros((h, w), np.uint8)
                    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
                    crop = cv2.copyTo(roi, filled)
                if refine:
                    crop = correction.apply(crop, a, snap['crop_bg'])
                t_front, lag = timings[r0-lo]
                t_last, _ = timings[r1-1-lo]
                obj = dict(x0=a,x1=b,row0=r0,row1=r1,
                           area=area,crop=crop,t_front=t_front,
                           t_last=t_last,cam_lag_ms=lag,
                           track_id=track.ident,
                           track_row0=track.lo,
                           track_row1=track.last + 1,
                           camera_rows_per_sec=camera_rows_per_sec)
                if center_timing:
                    set_center_time(obj, start + float(centroids[i, 1]), row_time)
                found.append(obj)
            profile_t4 = perf_counter_ns()
            if diagnostic:
                try:
                    transitions = np.diff(np.pad(mask != 0, ((0,0),(1,1))).astype(np.int8), axis=1)
                    ys, xs = np.nonzero(transitions)
                    post = None
                    if len(xs) <= 20000:
                        post = [[int(y), int(a), int(b)] for y,a,b in zip(ys[::2], xs[::2], xs[1::2])]
                    rec.track(entry, dict(track_id=track.ident, row0=track.lo,
                        row1=track.last+1, x0=track.x0, x1=track.x1,
                        raw_area=track.area, reason='segmented' if found else 'empty',
                        components=components, mask_origin=[start,left],
                        mask_shape=list(mask.shape), post_runs=post,
                        raw_runs=[list(r) for r in track.runs] if len(track.runs) <= 10000 else None,
                        emitted=len(found)))
                except Exception as e:
                    rec.error(e)
            with self._stream_counts_lock:
                self.stream_emitted += len(found)
                if not found:
                    self.stream_empty += 1
                    self.rejected += 1
            snap['cut_profile'] = dict(mask_ms=(profile_t1-profile_t0)/1e6,
                morph_ms=(profile_t2-profile_t1)/1e6,
                components_ms=(profile_t3-profile_t2)/1e6,
                crop_ms=(profile_t4-profile_t3)/1e6)
            return found, at_edge

        def stream_status(self):
            n = max(1, self.stream_pieces)
            return (f'STREAM: tracker_backend={tracker_backend} cut_backend={cut_backend} '
                    f'cut_cpp_errors={self._cut_cpp_errors} '
                    f'active={len(self._tracker.active)}, '
                    f'finished={self.stream_finished}, emitted={self.stream_emitted}, '
                    f'empty={self.stream_empty}, invalid={self.stream_invalid}, '
                    f'resets={self.stream_resets}, '
                    f'mask={self.stream_mask_ns/n/1e6:.3f} ms/piece, '
                    f'track={self.stream_track_ns/n/1e6:.3f} ms/piece')

    return StreamingObjectDetector

