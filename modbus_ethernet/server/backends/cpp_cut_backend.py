"""C++ STREAM crop backend. Input snapshots stay owned by Python during the call."""

import ctypes as C
from time import perf_counter_ns

import numpy as np

from ..grain_input import MODES
from ..paths import CPP_BUILD_DIR


class _Item(C.Structure):
    _fields_ = [("x0", C.c_int), ("x1", C.c_int),
                ("row0", C.c_int64), ("row1", C.c_int64),
                ("area", C.c_int), ("width", C.c_int), ("height", C.c_int),
                ("offset", C.c_size_t), ("bytes", C.c_size_t)]


class _Stats(C.Structure):
    _fields_ = [("count", C.c_int), ("at_edge", C.c_int), ("invalid", C.c_int),
                ("mask_ms", C.c_double), ("morph_ms", C.c_double),
                ("components_ms", C.c_double), ("crop_ms", C.c_double),
                ("output_bytes", C.c_size_t)]


class CppCut:
    def __init__(self, with_centroids=False, prepare_npu=False, correction=None):
        library = CPP_BUILD_DIR / "libjelly_cut.so"
        if not library.exists():
            raise RuntimeError(f"нет C++ библиотеки вырезания: {library}")
        self.lib = C.CDLL(str(library))
        self.lib.jelly_cut.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_size_t,
            C.c_int, C.c_void_p, C.c_size_t, C.c_int64, C.c_int64,
            C.c_int, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int,
            C.c_int, C.c_int, C.c_int, C.POINTER(C.c_void_p),
            C.POINTER(_Stats), C.c_void_p, C.c_size_t]
        self.lib.jelly_cut.restype = C.c_int
        self.refine = None
        if correction is not None and correction.mode != 'off':
            self.refine = getattr(self.lib, "jelly_cut_refine", None)
            if self.refine is None:
                raise RuntimeError("crop_correction: выполните make -C cpp libjelly_cut.so")
            self.refine.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_int,
                                    C.c_int, C.c_int, C.c_void_p, C.c_size_t]
            self.refine.restype = C.c_int
            self.mode = MODES.index(correction.mode)
            self.threshold = (correction.red_delta if correction.mode == 'red_delta'
                              else correction.red_threshold)
            self.min_pixels = correction.min_pixels
        self.with_centroids = with_centroids
        export_args = [C.c_void_p, C.POINTER(_Item), C.c_size_t, C.c_void_p, C.c_size_t]
        if with_centroids:
            self.export = getattr(self.lib, "jelly_cut_export_with_centroids", None)
            if self.export is None:
                raise RuntimeError("для valve_timing=centroid пересоберите: "
                                   "make -C cpp libjelly_cut.so")
            export_args.append(C.POINTER(C.c_double))
        else:
            self.export = self.lib.jelly_cut_export
        self.export.argtypes = export_args + [C.c_void_p, C.c_size_t]
        self.export.restype = C.c_int
        self.export_npu = None
        if prepare_npu:
            self.policy = getattr(self.lib, 'jelly_cut_input_policy', None)
            if self.policy is None:
                raise RuntimeError('Пересоберите make -C cpp libjelly_cut.so')
            self.policy.argtypes = [C.c_void_p, C.c_double, C.POINTER(C.c_int), C.c_size_t]
            self.policy.restype = C.c_int
            self.export_npu = getattr(self.lib, "jelly_cut_export_npu", None)
            if self.export_npu is None:
                raise RuntimeError("для cut_prepare_npu пересоберите: "
                                   "make -C cpp libjelly_cut.so")
            self.export_npu.argtypes = [
                C.c_void_p, C.POINTER(_Item), C.c_size_t, C.c_void_p, C.c_size_t,
                C.POINTER(C.c_double), C.c_int, C.c_int, C.POINTER(C.c_double),
                C.c_void_p, C.c_size_t]
            self.export_npu.restype = C.c_int
        self.lib.jelly_cut_destroy.argtypes = [C.c_void_p]
        self.lib.jelly_cut_destroy.restype = None

    def extract(self, snap, *, left, right, halo, x0, x1, edge, min_area,
                median_kernel, open_kernel, close_kernel, npu_size=None):
        start_ns = perf_counter_ns()
        rows = np.ascontiguousarray(snap['rows'], dtype=np.uint8)
        runs = np.ascontiguousarray(snap['track'].runs, dtype=np.int64).reshape(-1, 3)
        if rows.ndim != 3 or rows.shape[2] != 3:
            raise ValueError("ожидается снимок BGR [строки, столбцы, 3]")
        if not runs.size:
            runs = np.zeros((1, 3), dtype=np.int64)
            n_runs = 0
        else:
            n_runs = len(runs)
        handle, stats = C.c_void_p(), _Stats()
        error = C.create_string_buffer(256)
        call_ns = perf_counter_ns()
        rc = self.lib.jelly_cut(rows.ctypes.data, rows.shape[0], rows.shape[1],
            rows.strides[0], int(snap.get('x_offset', 0)), runs.ctypes.data,
            n_runs, snap['lo'], snap['hi'], left, right, halo, x0, x1,
            edge, min_area, median_kernel, open_kernel, close_kernel,
            C.byref(handle), C.byref(stats), error, len(error))
        export_start_ns = perf_counter_ns()
        if rc != 0:
            raise RuntimeError(f"C++ вырезание: {error.value.decode(errors='replace')}")
        profile = None
        try:
            if self.refine is not None and stats.count:
                addr, columns = None, 0
                if self.mode == MODES.index('red_delta'):
                    bg = np.ascontiguousarray(snap['crop_bg'], dtype=np.uint8)
                    if bg.ndim != 2 or bg.shape[1] != 3:
                        raise ValueError("red_delta: нужен фон BGR [ширина, 3]")
                    addr, columns = bg.ctypes.data, len(bg)
                rc = self.refine(handle, self.mode, addr, columns, self.threshold,
                                 self.min_pixels, error, len(error))
                if rc != 0:
                    raise RuntimeError(error.value.decode(errors='replace'))
            # Views hold one NumPy-owned output buffer per snapshot.
            output_bytes = stats.output_bytes
            prepare_ms = None
            areas = None
            if npu_size is not None:
                width, height = npu_size[:2]
                cap, measure = npu_size[2:] if len(npu_size) > 2 else (0.0, False)
                if not (self.export_npu and 1 <= width <= 4096 and 1 <= height <= 4096):
                    raise ValueError("C++ вырезание: неподдерживаемый вход NPU")
                if measure:
                    areas = (C.c_int * stats.count)()
                if (cap or measure) and self.policy(handle, cap, areas, stats.count):
                    raise RuntimeError('C++: ошибка настройки подготовки входа')
                tensor_bytes = height * width * 3
                output_bytes = tensor_bytes * stats.count
                if output_bytes > 64 * 1024**2:
                    raise RuntimeError("C++ вырезание: тензоры превышают 64 МиБ")
                prepare_ms = C.c_double()
            pixels = np.empty(max(1, output_bytes), dtype=np.uint8)
            items = (_Item * max(1, stats.count))()
            args = (handle, items, stats.count, pixels.ctypes.data, output_bytes)
            centers = (C.c_double * stats.count)() if self.with_centroids else None
            if prepare_ms is not None:
                rc = self.export_npu(*args, centers, width, height,
                                     C.byref(prepare_ms), error, len(error))
            else:
                if centers is not None:
                    args += (centers,)
                rc = self.export(*args, error, len(error))
            if rc != 0:
                raise RuntimeError(f"C++ вырезание: {error.value.decode(errors='replace')}")
            objects_start_ns = perf_counter_ns()
            found = []
            for index in range(stats.count):
                item = items[index]
                if prepare_ms is None:
                    shape = (item.height, item.width, 3)
                    expected = item.width * item.height * 3
                else:
                    shape = (1, height, width, 3)
                    expected = tensor_bytes
                if item.bytes != expected:
                    raise RuntimeError("C++ вырезание: неверный размер результата")
                if item.offset > output_bytes or item.bytes > output_bytes-item.offset:
                    raise RuntimeError("C++ вырезание: результат вне выходного буфера")
                image = pixels[item.offset:item.offset+item.bytes].reshape(shape)
                obj = (item.x0, item.x1, item.row0, item.row1, item.area, image)
                if centers is not None:
                    obj += (centers[index],)
                found.append(obj)
            end_ns = perf_counter_ns()
            profile = {"mask_ms":stats.mask_ms,"morph_ms":stats.morph_ms,
                       "components_ms":stats.components_ms,"crop_ms":stats.crop_ms,
                       "bridge_prep_ms":(call_ns-start_ns)/1e6,
                       "bridge_call_ms":(export_start_ns-call_ns)/1e6,
                       "bridge_export_ms":(objects_start_ns-export_start_ns)/1e6,
                       "bridge_objects_ms":(end_ns-objects_start_ns)/1e6}
            if prepare_ms is not None:
                profile["cut_prepare_ms"] = prepare_ms.value
                if areas is not None:
                    profile["post_areas"] = list(areas)
            return found, stats.at_edge, stats.invalid, profile
        finally:
            cleanup_ns = perf_counter_ns()
            self.lib.jelly_cut_destroy(handle)
            if profile is not None:
                profile['bridge_cleanup_ms'] = (
                    perf_counter_ns()-cleanup_ns)/1e6
