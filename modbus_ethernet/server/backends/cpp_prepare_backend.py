"""Native OpenCV resize/pad/BGR-to-RGB; output owned by NumPy."""
import ctypes as C

import numpy as np

from ..paths import CPP_BUILD_DIR


class CppPrepare:
    def __init__(self):
        self.lib = C.CDLL(str(CPP_BUILD_DIR / 'libjelly_prepare.so'))
        self.prepare = getattr(self.lib, 'jelly_prepare_rgb_scaled', None)
        if self.prepare is None:
            raise RuntimeError('Пересоберите make -C cpp libjelly_prepare.so')
        self.prepare.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_size_t,
                                 C.c_void_p, C.c_int, C.c_int, C.c_double,
                                 C.c_void_p, C.c_size_t]
        self.prepare.restype = C.c_int

    def __call__(self, crop_bgr, width, height, cap=0.0):
        crop = np.ascontiguousarray(crop_bgr, dtype=np.uint8)
        if crop.ndim != 3 or crop.shape[2] != 3 or not all(crop.shape):
            raise ValueError('expected nonempty BGR crop')
        output = np.empty((1,height,width,3), dtype=np.uint8)
        error = C.create_string_buffer(256)
        rc = self.prepare(crop.ctypes.data, crop.shape[1], crop.shape[0],
                          crop.strides[0], output.ctypes.data, width, height,
                          cap, error, len(error))
        if rc: raise RuntimeError(error.value.decode(errors='replace'))
        return output
