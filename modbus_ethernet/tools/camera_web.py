"""Настройка цвета Jelly4 на стенде. Камеру открывает только этот процесс."""

import argparse
from collections import deque
from ctypes import byref, c_float, c_int, create_string_buffer
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Lock
import time

import numpy as np

from server import line_camera as lc
from server.sensor_correction import OUTPUT_SHIFTS


TOOLS = Path(__file__).resolve().parent
HARDWARE = {
    "gain": ("KSJ_AWAIBA_GetGain", "KSJ_AWAIBA_SetGain", 255),
    "black_level": ("KSJ_AWAIBA_GetBlackLevel", "KSJ_AWAIBA_SetBlackLevel", 255),
    "sensitivity": ("KSJ_SensitivityGetMode", "KSJ_SensitivitySetMode", 4),
}
PREVIEW_BLOCKS = 12
SETTLE_SECONDS = 0.25


class StaleView(ValueError):
    pass


def _number(value, low, high, name, *, integer=False):
    kind = type(value)
    if (kind not in (int, float) or (integer and kind != int)
            or not low <= value <= high):
        raise ValueError(f"{name}: ожидается число от {low} до {high}")
    return value


def _vector(values, size, low, high, name):
    if not isinstance(values, list) or len(values) != size:
        raise ValueError(f"{name}: ожидается {size} значений")
    return [_number(value, low, high, name) for value in values]


class CameraBench:
    def __init__(self, camera):
        self.camera = camera
        self.sdk = camera.ksj
        self.width = camera.width
        if camera.channels != 3:
            raise lc.CameraError("для цветовой настройки нужен захват BGR24")
        self.lock = Lock()
        self.buffer = create_string_buffer(camera.width * camera.height * camera.channels)
        self.shape = (camera.height, camera.width, camera.channels)
        self.segments = self._get("KSJ_AWAIBA_GetSegmentNum") or 0
        matrix = camera._load_color(dict(lc._flat_settings(), dark_subtract=False))
        self.settings = {
            "sensor_correction": {"mode": "off", **lc._flat_settings().get("sensor_correction", {})},
            "white_balance": list(camera.white_balance),
            "ccm": (np.eye(3) if matrix is None else matrix).tolist(),
        }
        self.revision = self.frame_id = 0
        self.frames = deque(maxlen=6)
        self.settle_until = time.monotonic() + SETTLE_SECONDS

    def _get(self, name, *args, value_type=c_int):
        fn = getattr(self.sdk, name, None)
        result = value_type()
        if fn is not None and fn(lc.IDX, *args, byref(result)) >= 0:
            return result.value
        return None

    def _read_hardware(self):
        gain = [self._get(HARDWARE["gain"][0], i) for i in range(self.segments)]
        return {
            "gain_sdk": gain,
            "gain": [None if v is None else 255 - v for v in gain],
            "black_level": [self._get(HARDWARE["black_level"][0], i)
                            for i in range(self.segments)],
            "sensitivity": [self._get(HARDWARE["sensitivity"][0])],
            "wb_mode": self._get("KSJ_WhiteBalanceGet"),
            "ccm_mode": self._get("KSJ_ColorCorrectionGet"),
        }

    def _state(self):
        readings = self._read_hardware()
        values = dict(self.settings)
        supported = {}
        for name, (_, setter, _) in HARDWARE.items():
            parts = readings[name]
            supported[name] = (bool(parts) and all(p is not None for p in parts)
                               and hasattr(self.sdk, setter))
            values[name] = parts[0] if parts and len(set(parts)) == 1 else None
        return {
            "revision": self.revision, "width": self.width, "height": self.camera.height,
            "values": values, "readback": readings, "editable": supported,
            "output_defaults": OUTPUT_SHIFTS,
            "exposure_ms": self._get("KSJ_ExposureTimeGet", value_type=c_float),
            "rate": self._get("KSJ_GetFixedFrameRateEx", value_type=c_float),
        }

    def state(self):
        with self.lock:
            return self._state()

    def apply(self, incoming):
        incoming = dict(incoming)
        revision = _number(incoming.pop("revision", None), 0, 2**53 - 1,
                           "revision", integer=True)
        if not incoming or set(incoming) - {*HARDWARE, "ccm", "white_balance", "sensor_correction"}:
            raise ValueError("неизвестные или пустые настройки")
        software = {}
        sensor = None
        if "sensor_correction" in incoming:
            cfg = incoming["sensor_correction"]
            sensor = lc.SensorCorrection(cfg, self.width, self.camera.height)
            software["sensor_correction"] = cfg
        if "white_balance" in incoming:
            software["white_balance"] = _vector(incoming["white_balance"], 3, 0.01, 5, "WB")
        if "ccm" in incoming:
            matrix = incoming["ccm"]
            if not isinstance(matrix, list) or len(matrix) != 3:
                raise ValueError("CCM: ожидается матрица 3×3")
            software["ccm"] = [_vector(row, 3, -5, 5, "CCM") for row in matrix]

        with self.lock:
            if revision != self.revision:
                raise StaleView("настройки уже изменились, проверьте текущие значения")
            state = self._state()
            writes = []
            for name, (_, setter, limit) in HARDWARE.items():
                if name not in incoming:
                    continue
                value = _number(incoming[name], 0, limit, name, integer=True)
                if not state["editable"][name]:
                    raise ValueError(f"{name}: SDK не позволяет подтвердить изменение")
                for segment, previous in enumerate(state["readback"][name]):
                    if value == previous:
                        continue
                    args = (lc.IDX,) if name == "sensitivity" else (lc.IDX, segment)
                    fn = getattr(self.sdk, setter)
                    if name == "gain":
                        value_set = lc._gain_to_sdk(value)
                        previous_set = lc._gain_to_sdk(previous)
                    else:
                        value_set, previous_set = value, previous
                    writes.append((name, fn, args, value_set, previous_set))

            if not writes and all(self.settings[k] == v for k, v in software.items()):
                return state
            self.revision += 1
            self.frames.clear()
            attempted = []
            try:
                for name, fn, args, value, previous in writes:
                    attempted.append((fn, args, previous))
                    code = fn(*args, value)
                    if code != 0:
                        raise lc.CameraError(f"{name}: код SDK {code}")
                readings = self._read_hardware()
                for name, *_ in writes:
                    if any(value != incoming[name] for value in readings[name]):
                        raise lc.CameraError(f"{name}: SDK вернул {readings[name]}")
            except lc.CameraError as exc:
                restore_errors = [fn(*args, old) for fn, args, old in reversed(attempted)]
                if any(restore_errors):
                    raise lc.CameraError(f"{exc}. Ошибка возврата параметров {restore_errors}") from exc
                raise
            finally:
                if writes:
                    self.settle_until = time.monotonic() + SETTLE_SECONDS

            if sensor is not None:
                self.camera.sensor = None if sensor.mode == "off" else sensor
            self.settings.update(software)
            self.camera._set_color(self.settings["white_balance"], self.settings["ccm"])
            return self._state()

    def _read_block(self):
        rc = self.sdk.KSJ_CaptureRgbData(lc.IDX, self.buffer)
        if rc != 0:
            raise lc.CameraError(f"захват: код SDK {rc}")
        return np.frombuffer(self.buffer, np.uint8).reshape(self.shape)

    def preview(self):
        with self.lock:
            for _ in range(lc.SKIP_PIECES):
                self._read_block()
            while time.monotonic() < self.settle_until:
                self._read_block()

            raw_bgr = np.concatenate([self._read_block().copy() for _ in range(PREVIEW_BLOCKS)])
            if self.camera.sensor is not None and lc.FLIP_PIECES:
                blocks = raw_bgr.reshape(PREVIEW_BLOCKS, *self.shape)
                raw_bgr = blocks[:, ::-1].copy().reshape(raw_bgr.shape)
            raw = raw_bgr[:, :, ::-1]
            corrected = self.camera.process(raw_bgr)[:, :, ::-1]
            self.frame_id += 1
            self.frames.append((self.frame_id, raw, corrected))
            return {
                "id": self.frame_id, "revision": self.revision, "rows": raw.shape[0],
                "raw": np.rint(np.median(raw, axis=0)).astype(np.uint8).tolist(),
                "corrected": np.rint(np.median(corrected, axis=0)).astype(np.uint8).tolist(),
            }

    def measure(self, request):
        preview_id = _number(request.get("id"), 1, 2**53 - 1, "id", integer=True)
        radius = _number(request.get("radius"), 1, 128, "Полуширина", integer=True)
        positions = request.get("positions")
        if not isinstance(positions, list) or len(positions) != 4:
            raise ValueError("укажите четыре центра плашек")
        for pos in positions:
            _number(pos, radius, self.width - radius - 1, "Центр плашки", integer=True)
        if any(b - a <= 2 * radius for a, b in zip(positions, positions[1:])):
            raise ValueError("центры укажите слева направо, области не должны пересекаться")

        with self.lock:
            for frame_id, raw, corrected in self.frames:
                if frame_id == preview_id:
                    return {
                        "revision": self.revision,
                        "patches": [
                            {"raw": _patch_stats(raw[:, x-radius:x+radius+1]),
                             "corrected": _patch_stats(corrected[:, x-radius:x+radius+1])}
                            for x in positions
                        ],
                    }
        raise StaleView("изображение уже обновилось, повторите измерение")


def _patch_stats(samples):
    pixels = samples.reshape(-1, 3)
    p10, median, p90 = np.percentile(pixels, [10, 50, 90], axis=0)
    return {
        "rgb": median.tolist(),
        "spread": (p90 - p10).round(1).tolist(),
        "zero_pct": ((pixels == 0).mean(axis=0) * 100).round(1).tolist(),
        "max_pct": ((pixels == 255).mean(axis=0) * 100).round(1).tolist(),
    }


class CameraHandler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(10)
        super().setup()

    def log_message(self, fmt, *args):
        pass

    def _reply(self, code, kind, body):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, payload):
        self._reply(code, "application/json; charset=utf-8",
                    json.dumps(payload, ensure_ascii=False).encode("utf-8"))

    def _run(self, fn, *args):
        try:
            self._json(200, fn(*args))
        except StaleView as exc:
            self._json(409, {"error": str(exc)})
        except ValueError as exc:
            self._json(400, {"error": str(exc)})
        except lc.CameraError as exc:
            self._json(503, {"error": str(exc)})

    def do_GET(self):
        if self.path == "/":
            self._reply(200, "text/html; charset=utf-8", (TOOLS / "camera_web.html").read_bytes())
        elif self.path == "/api/reference":
            self._reply(200, "application/json; charset=utf-8",
                        (TOOLS / "spyder_checkr_24.json").read_bytes())
        elif self.path == "/api/state":
            self._run(self.server.bench.state)
        elif self.path == "/api/preview":
            self._run(self.server.bench.preview)
        else:
            self._json(404, {"error": "страница не найдена"})

    def do_POST(self):
        actions = {"/api/settings": self.server.bench.apply, "/api/measure": self.server.bench.measure}
        action = actions.get(self.path)
        if action is None:
            self._json(404, {"error": "команда не найдена"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if self.headers.get_content_type() != "application/json" or not 0 < size <= 8192:
                raise ValueError("ожидается JSON размером до 8192 байт")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError("ожидается объект JSON")
        except (ValueError, TimeoutError) as exc:
            self._json(400, {"error": str(exc)})
            return
        self._run(action, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", default="127.0.0.1", help="IP для доступа к веб-интерфейсу")
    parser.add_argument("--port", default=8080, type=int)
    args = parser.parse_args()
    # Wait for active handlers before closing the SDK, including on Ctrl+C.
    camera = lc.LineCamera()
    try:
        with ThreadingHTTPServer((args.bind, args.port), CameraHandler) as server:
            server.daemon_threads = False
            camera.open()
            server.bench = CameraBench(camera)
            port = server.server_address[1]
            print(f"Настройка Jelly4: http://{args.bind}:{port}", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except (lc.CameraError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    finally:
        camera.close()


if __name__ == "__main__":
    main()
