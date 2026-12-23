"""
Съёмка объекта линейной камерой CatchBEST Jelly4.

Детекция повторяет рабочую версию capture_simple.py: скользящее окно из
последних порций, маска отличия от фона, морфология и связные компоненты.
Объект считается снятым, когда он целиком помещается в окно и не касается
его краёв.

Отличие от capture_simple.py одно: вместо вырезки по габаритам объекта
отдаётся кадр постоянной высоты FRAME_HEIGHT во всю ширину сенсора, где
объект стоит по центру, а вокруг - настоящий фон из того же потока.
Приложение ждёт именно 2048 пикселей в строке и берёт высоту из регистра
состояния, поэтому кадр должен быть предсказуемого размера.

Перед запуском нужна переменная окружения, иначе плагины камеры
не найдутся (читается при старте процесса, изнутри Python уже поздно):

    LD_LIBRARY_PATH=/opt/ksjapi/arm64 python3 dsp_protocol.py

Проверки и калибровки камеры (снимок, подборы выдержки, усиления,
чёрного, выравнивание) - в camera_tools.py:

    ./run.sh camera --selftest     # детекция без железа
    ./run.sh camera --snap 3       # что видит камера

Старые вызовы "python3 line_camera.py --ключ" тоже работают.
"""

import math
import os
import queue
import sys
import threading
import time
import traceback
import warnings
from collections import deque
from ctypes import (CDLL, byref, c_bool, c_float, c_int, c_uint, c_ushort,
                    create_string_buffer)

import cv2
from . import diagnostic_capture as diag
import numpy as np

from . import valve_config
from .sensor_correction import SensorCorrection
from .grain_input import CropCorrection
from .batch_capture import BatchSettings, GrainBatch
from .paths import CALIBRATION_DIR, calibration_input

if sys.platform == "win32":
    from ctypes import WinDLL
    SDK_DIR = (r"C:\Program Files (x86)\CatchBEST\IndustryCamera"
               r"\Applications\KSJShow\x64")
    LIB = "KSJApi64.dll"
else:
    SDK_DIR = "/opt/ksjapi/arm64"
    LIB = "libksjapi.so"

# --------------------------------------------------------------------------
# Камера
# --------------------------------------------------------------------------

IDX = 0
SENSOR_WIDTH = 2048
SENSOR_ROWS = 2             # физических ряда у сенсора Awaiba
LINES = 4                   # считываний сенсора в порции: 1 мс при 4000
# Выдержка строки, мс. Предел - меньше половины периода считывания
# (оба ряда сенсора экспонируются по очереди): при 2000 в секунду это
# до 0.24 мс, при 4000 - до 0.12. Проверка: --exposure-sweep.
EXPOSURE_MS = 0.12
TRIGGER_MODE = 3            # 3 = фиксированная частота строк
# Считываний в секунду, по две строки на считывание. Предельный темп
# зависит от выдержки и размера порции. Проверка: ./run.sh camera-rate.
FIXED_RATE = 5000.0
# Усиление сегментов сенсора, как его принимает KSJ_AWAIBA_SetGain:
# 0..255, больше - ярче (проверено перебором: 0 - лента около 135, 200 -
# в 255). Читается обратно оно перевёрнутым: KSJ_AWAIBA_GetGain отдаёт
# 255 - значение, поэтому --color-info при 200 показывает 55. На яркость
# сильнее усиления влияет уровень чёрного (camera.black_level).
# Подбор: ./run.sh camera --gain-sweep.
GAIN = 0

from .valve_config import CONFIG as _LOG_CONFIG
CUT_CONFIG = dict(_LOG_CONFIG.get("processing") or {})
CROP_CORRECTION = CropCorrection.parse(CUT_CONFIG.get('crop_correction', {}))
STREAM_MAX_ASSEMBLY_MS = CUT_CONFIG.get("max_track_assembly_ms", 0)
CUT_ASYNC = bool(CUT_CONFIG.get("async_cut", False))
CUT_BACKEND = str(CUT_CONFIG.get("cut_backend", "python")).lower()
CUT_PREPARE_NPU = bool(CUT_CONFIG.get("cut_prepare_npu", False))
DETECTION_BACKEND = str(CUT_CONFIG.get("detection_backend", "python")).lower()
STREAM_TRACKER_BATCH = bool(CUT_CONFIG.get("tracker_batch", False))
TRACKER_BACKEND = str(CUT_CONFIG.get("tracker_backend", "python")).lower()
MASK_CAPTURE_BLOCKS = int(CUT_CONFIG.get("mask_capture_blocks", 0))
MASK_CAPTURE_DIR = str(CUT_CONFIG.get("mask_capture_dir", "mask_captures"))
CENTER_VALVE_TIMING = (_LOG_CONFIG.get("sorting") or {}).get("valve_timing") == "centroid"
if MASK_CAPTURE_BLOCKS < 0 or MASK_CAPTURE_BLOCKS > 60000:
    raise ValueError("processing.mask_capture_blocks: значение должно быть 0..60000")
CUT_QUEUE_SIZE = max(1, int(CUT_CONFIG.get("cut_queue_size", 32)))
CUT_WORKERS = int(CUT_CONFIG.get("cut_workers", 1))
if CUT_WORKERS not in (1, 2, 3):
    raise ValueError("processing.cut_workers должен быть 1, 2 или 3")
# Safe A/B switches: false restores the unoptimized STREAM path.
STREAM_TRACK_PREFILTER = bool(CUT_CONFIG.get("track_prefilter", True))
STREAM_SNAPSHOT_BAND = bool(CUT_CONFIG.get("snapshot_band", True))
STREAM_TRACK_INDEX = bool(CUT_CONFIG.get("tracker_index", True))
LOG_DETECTOR_DEBUG = bool((_LOG_CONFIG.get("logging") or {}).get("log_detector_debug", False))
# Measurements are enabled during sorting; they do not alter segmentation.
PIPELINE_TIMING = bool((_LOG_CONFIG.get("logging") or {}).get("pipeline_timing", True))
STREAM_WARN_MS = max(0.0, float((_LOG_CONFIG.get("logging") or {}).get("stream_warn_ms", 5.0)))

STREAM_TRACKING = True # Если истинно, применяется отдельный модуль детекции 
# который находится в stream_detector.py

# Максимальный горизонтальный зазор
# для объединения близких интервалов
STREAM_LINK_X = 10

# Минимальная длина интервала в пикселях
STREAM_MIN_RUN = 3

def _gain_to_sdk(gain):
    """Усиление из настроек -> значение для KSJ_AWAIBA_SetGain."""
    return max(0, min(255, int(gain)))

# Полоса, по которой ищутся предметы: вся освещённая лента, а не её
# середина. Строки кадра идут на всю ширину сенсора, поэтому и решать,
# есть ли в строке предмет, надо по всей ленте: предмет у края, которого
# детектор не видит, при сборке кадра режется пополам. На снимке лента
# освещена от x = 405 до 1854 (синий канал выше 80), берём с запасом.
X0, X1 = 420, 1840

# Строки внутри порции камера отдаёт в обратном порядке, сверху самая
# свежая. Порции переворачиваются сразу при захвате, см. _grabber.
FLIP_PIECES = True
# Перевернуть готовый кадр целиком перед отправкой. Это нужно, если в
# приложении предметы должны ехать в другую сторону. Целостность кадра
# от этого не зависит: переворот всего кадра - то же, что ваша идея
# переставить фрагменты в обратном порядке.
FLIP_OUTPUT = False
# Считать каждый второй столбец: предметы шире 20 пикселей, а работы
# вдвое меньше - полоса стала почти вдвое шире прежней.
COL_STEP = 2
BW = X1 - X0
ROWS_PER_SEC = FIXED_RATE * SENSOR_ROWS

# --------------------------------------------------------------------------
# Детекция
# --------------------------------------------------------------------------

BG_ROWS = 512               # строк пустого фона для калибровки
BG_FILE = CALIBRATION_DIR / "background.npy"
# Сами строки пустой ленты, а не только их медиана: ими заменяются соседи,
# которые торчат за край кадра. Это настоящий фон с настоящим шумом.
# Порядок строк в порции меняет и порядок строк фона, поэтому файл свой
# для каждого режима: строки, снятые до переворота, после него легли бы
# не той чётностью рядов сенсора.
# Выравнивание яркости по ширине (flat field). Свет и объектив дают дугу:
# в центре ярче, к краям темнее. SDK камеры попиксельной поправки не
# умеет (есть только общие LUT, гамма, баланс белого и усиление на две
# половины сенсора), поэтому каждая порция домножается здесь, сразу после
# захвата, на свой коэффициент для каждого столбца и канала. Дальше всё -
# график приложения, детекция, снимок, вырезки для сети - видят уже ровную
# картинку. Коэффициенты снимаются по пустой ленте:
#     ./run.sh camera --flat
# и лежат в flat.npy (fixed) или flat_peak.npy (peak).
FLAT_FILE = CALIBRATION_DIR / "flat.npy"
FLAT_PEAK_FILE = CALIBRATION_DIR / "flat_peak.npy"
FLAT_PIECES = 250               # порций на калибровку
# Чёрное: что камера даёт при закрытом объективе, по столбцу и каналу.
# Снимается ./run.sh camera --dark. Вычитается из каждой порции до
# выравнивания: иначе коэффициент выравнивания умножает и смещение
# чёрного, и тёмные предметы получают ложный оттенок.
DARK_FILE = CALIBRATION_DIR / "dark.npy"
DEFAULT_WHITE_BALANCE = (1.0, 1.0, 1.0)
FLAT_DEFAULTS = {
    "band": [],                 # полоса детектора [X0, X1]; пусто - из кода
    "median": None,             # ядро медианы (1, 3, 5); None - MEDIAN_KERNEL
    "dark_subtract": False,     # вычитать чёрное (dark.npy) до выравнивания
    "white_balance": DEFAULT_WHITE_BALANCE,  # множители R, G, B
    "ccm": None,                # цветовая матрица: None, "sdk" или 3x3 (RGB)
    "black_level": None,        # уровень чёрного сегментов; None - авто
    "gain": None,               # усиление 0..255, больше - ярче; None - GAIN
    "gain_cycle_on_open": False, # повторить смену gain после запуска захвата
    "sensitivity": None,        # какие 8 бит из 12 (режим SDK); None - не трогать
    "flat_field": False,        # применять выравнивание к каждой порции
    "flat_target": 156,         # к какой яркости приводить пустую ленту
    "flat_per_channel": True,   # свой коэффициент на B, G, R
    "flat_max_gain": 4.0,       # предел поправки в обе стороны
    "flat_mode": "fixed",       # fixed: flat.npy, peak: пик в полосе HMI
}


def _flat_settings():
    """Секция camera из config.json / config.yaml поверх FLAT_DEFAULTS."""
    cfg = dict(FLAT_DEFAULTS)
    try:
        from .valve_config import CONFIG
        cfg.update((CONFIG.get("camera") or {}))
    except Exception:
        pass
    return cfg


def valve_flat_band(width):
    """Границы HMI включают оба крайних столбца. Срез NumPy исключает правый."""
    registers = valve_config.REGISTERS
    return (min(width, registers[valve_config.FOV_LEFT_REG]),
            min(width, registers[valve_config.FOV_RIGHT_REG] + 1))


def peak_flat_gain(profile, band, max_gain):
    """Цель по среднему профилю двух рядов и отдельная поправка для каждого ряда."""
    left, stop = band
    if not 0 <= left < stop <= profile.shape[1]:
        raise ValueError("пустая рабочая полоса клапанов")
    levels = profile[:, left:stop]
    target = float(levels.mean(axis=0).max())
    if target < 8:
        raise ValueError("сигнал в рабочей полосе слишком слаб для выравнивания")
    if not np.isfinite(max_gain) or max_gain < 1:
        raise ValueError("camera.flat_max_gain должен быть конечным числом не меньше 1")
    gain = np.ones(levels.shape, dtype=np.float32)
    np.divide(target, levels, out=gain, where=levels >= 8)
    return target, np.clip(gain, 1 / max_gain, max_gain)


def _band_from_config():
    """
    Полоса детектора из config: camera.band = [от, до]. Свет и камеру
    двигают, а полоса должна совпадать с освещённой лентой: тёмные края
    за ней шумят, и если они попадают в полосу, каждая строка выглядит
    "занятой" - серия предметов не кончается никогда, и предметы не
    захватываются вовсе. Смотреть по snap.png (./run.sh camera --snap).
    """
    global X0, X1, MEDIAN_KERNEL
    cfg = _flat_settings()
    if cfg.get("median") is not None:
        k = int(cfg["median"])
        MEDIAN_KERNEL = k if k <= 1 or k % 2 else k + 1     # только нечётное
    band = cfg.get("band") or []
    if len(band) == 2 and 0 <= int(band[0]) < int(band[1]) <= SENSOR_WIDTH:
        X0, X1 = int(band[0]), int(band[1])

# Ядро медианы, снимающей решётку с готового кадра. Только нечётное:
# 1 отключает фильтр, 3 - рабочее значение, 5 уже портит детализацию
# вдоль хода ленты. Подробности в take().

MEDIAN_KERNEL = 3
_band_from_config()


BG_ROWS_FILE = CALIBRATION_DIR / ("background_rows_flip.npy" if FLIP_PIECES
                                  else "background_rows.npy")

# Построчный отбор. Строка считается занятой, если от фона отличается
# больше MIN_ROW_PIXELS пикселей. Серия занятых строк прерывается, когда
# подряд прошло GAP_ROWS пустых - запас нужен, чтобы тонкая перемычка
# предмета не разрывала его надвое. Серия становится предметом, если она
# не короче MIN_ROWS строк, набрала MIN_AREA пикселей и не задела края
# полосы (EDGE_OLD столбцов с каждой стороны).
MIN_ROW_PIXELS = 25
GAP_ROWS = 3
MIN_ROWS = 6
TH = 30
MIN_AREA = 50
# Вырезка предметов для сортировки. Маска строится так же, как в
# capture_simple.py, на котором набирались картинки для обучения: отличие
# от фона, открытие ядром OPEN_K (убрать одиночные точки), замыкание
# ядром CLOSE_K (залить разрывы контура), затем заливка дыр внутри.
# Всё вне маски - чёрное, как в обучающей выборке.
OPEN_K, CLOSE_K = 3, 11
OBJECT_PAD = 6              # строк запаса сверху и снизу серии
EDGE_OLD = 3                # столбцов у краёв полосы

# Кадр для приложения: всегда такой высоты, объект по центру.
FRAME_HEIGHT = 512

# Сколько пустых строк оставить вплотную к объекту сверху и снизу,
# прежде чем добирать кадр фоном. Подробности в _pick_rows.
# Строка "задета", если от фона отличается хотя бы TOUCH_PIXELS пикселей -
# это мягче, чем порог занятости MIN_ROW_PIXELS, и ловит кончики предметов,
# где пикселей мало. Задетые строки дополнительно расширяются на
# TOUCH_DILATE строк в обе стороны. По ним решается, торчит ли сосед за
# край кадра: кончик соседа не должен остаться в кадре полоской.
TOUCH_PIXELS = 2
TOUCH_DILATE = 3

# Доля занятых строк, выше которой фон считается негодным: на пустой
# ленте маска обязана молчать, и занятость под сотню означает, что
# background.npy разошёлся с тем, что видит камера.
BG_SANE_FRACTION = 0.75

# На сколько уровней сохранённый фон может разойтись с текущей
# картинкой, прежде чем его пересобрать. Порог TH = 15, так что
# расхождение в треть порога уже заметно портит маску.
BG_MAX_DRIFT = 5.0
# Запас строк в кольцевом буфере сверх окна - из него режется кадр.
BUFFER_ROWS = 2048

QUEUE_SIZE = 64

# Сколько строк отдавать детектору за раз. Порция камеры может быть совсем
# короткой (LINES = 4 - это 8 строк, 1 мс): так камера держит длинную
# выдержку. Но на каждую порцию у детектора есть постоянные расходы, и
# 1000 порций в секунду он не тянет. Поэтому захват склеивает подряд
# идущие порции в блок не меньше PROC_ROWS строк. Задержка решения от
# этого та же, что при порции такого размера.
PROC_ROWS = LINES * 2

# Порций, выбрасываемых сразу после открытия камеры: первые кадры она
# отдаёт неустоявшимися. Одной хватает с запасом, берём четыре - это
# меньше 40 мс при LINES = 64.
SKIP_PIECES = 4

# --------------------------------------------------------------------------
# График яркости строки - то, что приложение читает из блоков 106 и 20366.
#
# Камера отдаёт байты 0..255, а приложение рисует график в шкале до 16384
# (так же, как её рисовал генератор до подключения камеры). Поэтому
# значения домножаются на 64: 255 * 64 = 16320.
# --------------------------------------------------------------------------

GRAPH_SCALE = 64            # множитель под шкалу приложения
GRAPH_MAX = 16383           # потолок после домножения
GRAPH_ALPHA = 0.05          # вес новой строки в усреднённом графике
GRAPH_PERIOD_SEC = 0.05     # как часто обновлять график, 20 раз в секунду
LOG_CAMERA_CENTER_DIP = bool((_LOG_CONFIG.get("logging") or {}).get("camera_center_dip", True))
CENTER_DIP_CONFIRM_SAMPLES = 11   # около 0,5 с между первым и последним профилем
CENTER_DIP_MIN_DROP = 24          # уровней на шкале 0..255
CENTER_DIP_MIN_FRACTION = 0.30    # относительно более тёмного края


class CameraError(RuntimeError):
    pass


# The SDK documents these capture results as invalid image data.
DISCARD_FRAME_CODES = (-12, -13, -14)


def _check_sdk(operation, rc):
    if rc != 0:
        raise CameraError(f"{operation}: код SDK {rc}")


def _read_sdk(ksj, name, *args, value_type=c_int):
    getter = getattr(ksj, name, None)
    if getter is None:
        raise CameraError(f"в SDK отсутствует {name}")
    value = value_type()
    _check_sdk(name, getter(IDX, *args, byref(value)))
    return value.value


def _capture_format(ksj, scans_per_piece):
    """Return the validated size for an 8-bit-per-channel capture buffer."""
    width, height, bits = c_int(), c_int(), c_int()
    size_ex = getattr(ksj, "KSJ_CaptureGetSizeExEx", None)
    sample_bits = c_int()
    rc = size_ex(IDX, byref(width), byref(height), byref(bits),
                 byref(sample_bits)) if size_ex is not None else -3
    if rc == -3:
        _check_sdk("KSJ_CaptureGetSizeEx", ksj.KSJ_CaptureGetSizeEx(
            IDX, byref(width), byref(height), byref(bits)))
        sample_bits.value = 16 if _read_sdk(
            ksj, "KSJ_GetData16Bits", value_type=c_bool) else 8
    else:
        _check_sdk("KSJ_CaptureGetSizeExEx", rc)
    if sample_bits.value != 8:
        raise CameraError(f"захват требует 8 бит на канал, SDK вернул {sample_bits.value}")
    expected_height = SENSOR_ROWS * scans_per_piece
    if (width.value, height.value) != (SENSOR_WIDTH, expected_height):
        raise CameraError(f"SDK вернул порцию {width.value}×{height.value}, "
                          f"ожидалась {SENSOR_WIDTH}×{expected_height}")
    if bits.value not in (8, 24, 32):
        raise CameraError(f"SDK вернул {bits.value} бит на пиксель")
    return width.value, height.value, bits.value


# --------------------------------------------------------------------------
# Детектор. Работает порциями, без построчных циклов: при 16000 строк/с
# цикл по строкам в Python не успевал бы.
# --------------------------------------------------------------------------

def _row_median(s):
    """
    Медиана каждой строки (по оси 1), int16, форма (строки, 1, каналы).
    Через partition: в несколько раз быстрее np.median, результат тот же.
    """
    n = s.shape[1]
    k = n // 2
    if n % 2:
        return np.partition(s, k, axis=1)[:, k:k + 1]
    p = np.partition(s, (k - 1, k), axis=1)
    # Как np.median(...).astype(int16): среднее двух средних, к нулю.
    return ((p[:, k - 1:k].astype(np.float32) + p[:, k:k + 1]) / 2).astype(
        np.int16)


class ObjectDetector:
    """
    Построчный детектор.

    Для каждой строки считается одно число - сколько в полосе ленты
    пикселей отличается от фона. Строка занята, если их больше
    MIN_ROW_PIXELS. Подряд идущие занятые строки образуют серию; серия
    заканчивается, когда подряд прошло GAP_ROWS пустых строк.

    Серия и есть предмет - со всеми, кто проехал с ним бок о бок: они
    попадут в кадр целиком, потому что серия покрывает их все. Разрезать
    нечего, и границы порций ни на что не влияют.

    Ни скользящего окна, ни морфологии, ни связных компонент, ни
    отсеивания повторов: предмет виден ровно один раз - в тот момент,
    когда он закончился.
    """

    def __init__(self, full_bg, piece_rows, bg_rows=None):
        self.full_bg = np.asarray(full_bg, np.uint8)         # (W, 3)
        self.band_bg = self.full_bg[X0:X1:COL_STEP].astype(np.int16)
        # Записанные строки пустой ленты. Без них соседей заменяем
        # медианным фоном - ровнее настоящего, но годится.
        self.bg_rows = (None if bg_rows is None or len(bg_rows) < 2
                        else np.asarray(bg_rows, np.uint8))
        self.H = piece_rows
        self.buf_pieces = max(2, -(-BUFFER_ROWS // piece_rows))

        self.pieces = deque(maxlen=self.buf_pieces)
        self.touch = deque(maxlen=self.buf_pieces)   # задетые строки
        # Для каждой порции: (первая строка, строк, время конца захвата).
        # По нему считается, когда камера сняла любую строку буфера.
        self.times = deque(maxlen=self.buf_pieces)
        # Separate capture-to-STREAM telemetry, indexed by absolute row.
        # Values: time in the camera->detector queue, age since camera timestamp.
        self.piece_pipeline = deque(maxlen=self.buf_pieces)
        self._source_queue_wait_ms = 0.0
        self._source_camera_age_ms = 0.0
        # Кому отдавать готовую серию для сортировки: on_run(lo, hi).
        # None - серии нужны только для кадров съёмки.
        self.on_run = None
        self.ker_open = np.ones((OPEN_K, OPEN_K), np.uint8)
        self.ker_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                   (CLOSE_K, CLOSE_K))
        self.total = 0                  # сколько строк прошло всего
        self._history_first = 0         # абсолютная первая строка в pieces

        self.run_lo = None              # начало текущей серии
        self.run_hi = None              # конец (за последней занятой)
        self.run_px = 0                 # пикселей в серии
        self.run_edge = False           # серия задела край полосы
        self.gap = 0                    # пустых строк после серии
        self.pending = []               # серии, ждущие строк снизу
        self.frames_enabled = True      # собирать кадры для снимка
        self.batch_enabled = False
        self.batch = None
        self.batch_valid_from = 0

        self.gaps = 0                   # разрывов потока
        self.idle = 0                   # пустых порций
        self.replaced = 0               # соседей, убранных с края кадра
        self.rejected = 0               # серий, не прошедших отбор
        self.busy_streak = 0        # порций подряд, занятых целиком
        self.rebuilds = 0           # пересборок фона на ходу
        self.bg_warned = False
        self.short_buffer_warned = False

    def _rebuild_background(self):
        """
        Пересобрать фон по последним строкам, не останавливая ленту.

        Если лента "занята" дольше, чем весь буфер, предметов таких не
        бывает: картинка разошлась с фоном - например, после сбоя захвата
        камера сменила яркость. Без пересборки серия занятых строк не
        кончается никогда, и ни один предмет больше не выходит.

        Медиана по каждому столбцу за 2048 строк отбрасывает предметы:
        в любом столбце они занимают меньше половины строк. Поэтому пустая
        лента для этого не нужна. Не сработает только при сплошном слое
        предметов - тогда фон надо снимать на пустой ленте, как при старте.
        """
        stack = np.concatenate(self.pieces)
        new = np.median(stack[::2], axis=0).astype(np.uint8)
        shift = np.abs(new[X0:X1].astype(np.int16)
                       - self.full_bg[X0:X1].astype(np.int16)).mean()
        self.full_bg = new
        self.band_bg = new[X0:X1:COL_STEP].astype(np.int16)
        # Записанные строки фона сняты при прежней картинке - больше не
        # годятся; соседей на краю кадра заменяем медианой, подогнанной
        # по яркости.
        self.bg_rows = None
        # Пересчитать задетые строки в буфере уже по новому фону и
        # забыть незаконченную серию - она была ложной.
        self.touch = deque((self.row_stats(p)[0] >= TOUCH_PIXELS
                            for p in self.pieces), maxlen=self.buf_pieces)
        self.run_lo = self.run_hi = None
        self.run_px, self.run_edge, self.gap = 0, False, 0
        self.pending.clear()
        self.busy_streak = 0
        self.rebuilds += 1
        # Первая пересборка - подробно. Если они идут одна за другой, лента
        # всё время выглядит занятой, и строка на каждую только забивала
        # лог: дальше - одна сводка раз в 10 с.
        now = time.monotonic()
        if now - getattr(self, "_rebuild_said", -1e9) >= 10:
            more = getattr(self, "_rebuild_quiet", 0)
            if more:
                print(f"  камера: фон пересобирался ещё {more} раз - лента "
                      f"всё время выглядит занятой. Под камерой что-то "
                      f"лежит, поменялся свет или предметы идут сплошным "
                      f"потоком; в это время предметы могут теряться")
            else:
                print(f"  камера: лента {self.buf_pieces * self.H} строк "
                      f"подряд считалась занятой - фон разошёлся с картинкой "
                      f"на {shift:.1f} уровня. Фон пересобран по последним "
                      f"строкам (пересборка {self.rebuilds})")
            self._rebuild_said = now
            self._rebuild_quiet = 0
        else:
            self._rebuild_quiet = getattr(self, "_rebuild_quiet", 0) + 1

    def note_gap(self):
        """Потеряна порция. Текущую серию закрываем: в ней дыра."""
        self.gaps += 1
        self._close(force=True)
        if self.batch_enabled:
            self.pending.clear()
            self.batch_valid_from = self.total

    # --- приём порции ---------------------------------------------------

    def row_stats(self, piece):
        """
        На каждую строку: сколько пикселей отличается от фона и задет ли
        край полосы. Вычитание медианы по строке убирает общий дрейф
        подсветки - без него яркость уводит строку целиком за порог.
        """
        d = piece[:, X0:X1:COL_STEP].astype(np.int16)
        d -= self.band_bg
        # Медиана строки через partition и вычисления на месте - на треть
        # быстрее np.median с копиями, результат тот же до строки.
        s = d[:, ::4]
        k = s.shape[1] // 2
        np.subtract(d, np.partition(s, k, axis=1)[:, k:k + 1], out=d)
        np.abs(d, out=d)
        # Максимум по трём каналам срезами, а не .any(axis=2): по последней
        # оси numpy идёт медленно, так в несколько раз быстрее.
        hit = np.maximum(np.maximum(d[..., 0], d[..., 1]), d[..., 2]) > TH
        counts = hit.sum(axis=1) * COL_STEP          # в пикселях сенсора
        e = max(1, EDGE_OLD // COL_STEP)
        edge = hit[:, :e].any(axis=1) | hit[:, -e:].any(axis=1)
        return counts, edge

    def feed(self, piece, t_end=None, lag=0.0):
        """
        Принимает порцию строк, возвращает готовые кадры.

        t_end - когда захват порции закончился (time.monotonic). Нужно
        сортировке: задержка до клапанов отсчитывается от прохода
        предмета под камерой.
        """
        counts, edge = self.row_stats(piece)
        # A small grain may be narrower than the single-photo row threshold.
        # Batch photos confirm complete components by area before counting.
        if self.batch_enabled and self.frames_enabled:
            busy = counts >= max(TOUCH_PIXELS, MIN_ROW_PIXELS // 3)
            dense = counts > (X1 - X0) * BG_SANE_FRACTION
        else:
            dense = busy = counts >= MIN_ROW_PIXELS

        base = self._store_piece(piece, counts >= TOUCH_PIXELS, t_end, lag)

        if not busy.any():
            self.idle += 1

        # Одна порция может быть занята целиком - крупный предмет её
        # закрывает. А вот если лента "занята" подряд дольше, чем буфер,
        # предметов таких не бывает: это разошёлся фон, и маска срабатывает
        # на пустой ленте. Тогда не работает ни отбор, ни сборка кадра.
        self.busy_streak = (self.busy_streak + 1
                            if dense.mean() > BG_SANE_FRACTION else 0)
        if self.busy_streak > self.buf_pieces:
            self._rebuild_background()
            return []

        for i in range(piece.shape[0]):
            if busy[i]:
                if self.run_lo is None:
                    self.run_lo = base + i
                self.run_hi = base + i + 1
                self.run_px += int(counts[i])
                self.run_edge |= bool(edge[i])
                self.gap = 0
            elif self.run_lo is not None:
                self.gap += 1
                if self.gap >= GAP_ROWS:
                    self._close()
        # Диагностика активной серии
        if LOG_DETECTOR_DEBUG and self.run_lo is not None:
        
            run_len = self.run_hi - self.run_lo
        
            now = time.monotonic()
        
            if now - getattr(self, "_debug_at", 0) > 0.5:
        
                self._debug_at = now
        
                print(
                    f"DEBUG: "
                    f"busy={busy.mean():.0%}, "
                    f"max_pixels={counts.max()}, "
                    f"run_len={run_len}, "
                    f"run_area={self.run_px}, "
                    f"edge={self.run_edge}, "
                    f"gap={self.gap}, "
                    f"pending={len(self.pending)}",
                    flush=True
                )
        return self._ready()

    
    def _close(self, force=False):
        """Серия кончилась - решаем, предмет это или шум."""
    
        if self.run_lo is None:
            return
    
        lo, hi, px, edge = (
            self.run_lo,
            self.run_hi,
            self.run_px,
            self.run_edge
        )
    
        self.run_lo = self.run_hi = None
        self.run_px = 0
        self.run_edge = False
        self.gap = 0
    
        # Диагностика причин отбрасывания
        if force:
            self.rejected += 1
    
            print(
                f"ОТСЕЯНО: разрыв потока, "
                f"строк={hi - lo}"
            )
            return
    
        if hi - lo < MIN_ROWS:
            self.rejected += 1
    
            if LOG_DETECTOR_DEBUG:
                print(
                    f"ОТСЕЯНО: мало строк, "
                    f"{hi - lo} < {MIN_ROWS}"
                )
            return
    
        if px < MIN_AREA:
            self.rejected += 1
    
            if LOG_DETECTOR_DEBUG:
                print(
                    f"ОТСЕЯНО: малая площадь, "
                    f"{px} < {MIN_AREA}"
                )
            return
    
        # Рабочая сортировка остается без изменений
        if self.on_run is not None:
            self.on_run(lo, hi)
    
        if not self.frames_enabled:
            return
    
        # В режиме съёмки не отбрасываем весь кадр,
        # если один из объектов задел край полосы.
        if edge and LOG_DETECTOR_DEBUG:
            print(
                f"СЕРИЯ ЗАДЕЛА КРАЙ: "
                f"строк={hi - lo}, площадь={px}"
            )
    
        if LOG_DETECTOR_DEBUG:
            print(
                f"СЕРИЯ ПРИНЯТА: "
                f"строк={hi - lo}, площадь={px}"
            )
    
        self.pending.append((lo, hi))


    # --- выдача кадра ---------------------------------------------------

    def _ready(self):
        """Отдаёт кадры, под которые уже набрались строки снизу."""
        if self.batch_enabled and self.frames_enabled:
            return self._ready_batch()
        out = []
        while self.pending:
            lo, hi = self.pending[0]
            centre = (lo + hi) // 2
            if self.total < centre + FRAME_HEIGHT // 2:
                break                       # строк снизу ещё мало
            self.pending.pop(0)
            out.append(self._window(lo, hi))
        return out

    def _ready_batch(self):
        batch = self.batch
        if batch is None or batch.done:
            self.pending.clear()
            return []

        # Wait for a short tail of real rows, then label adjacent series
        # together. A grain in that shared margin is counted only once.
        while self.pending:
            lo, hi = self.pending[0]
            count = 1
            for next_lo, next_hi in self.pending[1:]:
                if next_lo > hi + 2 * OBJECT_PAD:
                    break
                hi = next_hi
                count += 1
            if self.total < hi + 2 * OBJECT_PAD + GAP_ROWS:
                break
            if self.run_lo is not None and self.run_lo <= hi + 2 * OBJECT_PAD:
                break
            del self.pending[:count]
            first = max(self._history_first, self.batch_valid_from, batch.first_row)
            if lo < first:
                continue
            started = self.row_time(lo)
            if started is not None and started < batch.started_at:
                continue
            start = (max(first, lo - OBJECT_PAD) + 1) & ~1
            stop = (hi + OBJECT_PAD + 1) & ~1
            rows = self._rows(start, stop - start)
            # Keep the original foreground before opening/closing. A rejected
            # neighbour still appears when copying a full-width strip.
            edges = [] if batch.settings.guard_edges else None
            _, _, stats, _ = self._object_labels(rows, edges)
            boxes = [(int(y), int(y + h)) for x, y, w, h, area in stats[1:]
                     if area >= MIN_AREA and h >= MIN_ROWS
                     and x >= EDGE_OLD and x + w <= X1 - X0 - EDGE_OLD
                     and y > 0 and y + h < len(rows)
                     and lo <= start + y + h // 2 < hi]
            for strip, occupied, grains in self._batch_strips(rows, boxes, edges, batch):
                reason = batch.add(strip, occupied, grains)
                if reason:
                    print(f"  камера: накопительный кадр готов, {reason}, {batch.progress()}")
                    return [batch.finish(self._bg_fill(0, FRAME_HEIGHT))]
        return []

    @staticmethod
    def _batch_strips(rows, boxes, edges=None, batch=None):
        if not boxes:
            return
        occupied = np.zeros(len(rows), dtype=bool)
        for lo, hi in boxes:
            occupied[lo:hi] = True
        # Include one real row around the grains, align both bounds to the
        # sensor's two-row parity, and merge any overlapping strips.
        changes = np.flatnonzero(np.diff(np.r_[False, occupied, False]))
        strips = []
        for lo, hi in zip(changes[::2], changes[1::2]):
            lo = max(0, lo - 1) & ~1
            hi = min(len(rows), (hi + 2) & ~1)
            if edges is not None:
                original = lo, hi
                while lo >= 2 and edges[lo]:
                    lo -= 2
                while hi < len(rows) and edges[hi-1]:
                    hi += 2
                if original != (lo, hi):
                    batch.expanded += 1
            if strips and lo <= strips[-1][1]:
                strips[-1] = min(strips[-1][0], lo), max(strips[-1][1], hi)
            else:
                strips.append((lo, hi))
        for lo, hi in strips:
            if edges is not None and (edges[lo] or edges[hi-1]):
                # Cannot find a clean cut inside the actual camera history.
                batch.unsafe += 1
                continue
            grains = sum(lo <= y < hi for y, _ in boxes)
            yield rows[lo:hi].copy(), int(occupied[lo:hi].sum()), grains

    def _store_piece(self, piece, touch, t_end, lag):
        """Store an immutable camera block and maintain its absolute row origin.

        Blocks are always `self.H` rows in this camera pipeline. Keeping the
        origin allows O(number of requested blocks) reads instead of scanning
        the entire 512-block history for every completed object.
        """
        first = self.total
        if len(self.pieces) == self.buf_pieces:
            self._history_first += self.pieces[0].shape[0]
        self.pieces.append(piece)
        self.touch.append(touch)
        self.times.append((first, len(piece), t_end, lag))
        self.piece_pipeline.append((self._source_queue_wait_ms,
                                    self._source_camera_age_ms))
        self.total += len(piece)
        return first

    def _time_record(self, row):
        """Locate timestamp for an absolute row in the fixed-size history."""
        if row < self._history_first or row >= self.total:
            return None
        index = (row - self._history_first) // self.H
        if 0 <= index < len(self.times):
            item = self.times[index]
            if item[0] <= row < item[0] + item[1]:
                return item
        # Defensive fallback if a nonstandard caller supplies short blocks.
        return next((item for item in reversed(self.times)
                     if item[0] <= row < item[0] + item[1]), None)

    def row_time(self, row):
        """
        Когда камера сняла абсолютную строку row (time.monotonic) или None.

        Порция кончается в момент возврата из захвата; строки внутри неё
        идут по времени сверху вниз с частотой ROWS_PER_SEC. Постоянная
        задержка передачи по USB сюда не входит - её поглощает задержка
        клапанов, которую подбирают на машине.
        """
        record = self._time_record(row)
        if record is None:
            return None
        first, n, t_end, _ = record
        if t_end is None:
            return None
        return t_end - (first + n - row) / ROWS_PER_SEC

    def row_lag(self, row):
        """На сколько мс позже своего времени камера отдала эту строку."""
        record = self._time_record(row)
        return record[3] if record is not None else 0.0

    def row_pipeline(self, row):
        """Queue wait and detector-start age for the block containing `row`.

        These are diagnostic *overlapping* components of the existing `Дет`
        clock, not additional time to sum with it. No SDK calls are made.
        """
        if row < self._history_first or row >= self.total:
            return 0.0, 0.0
        index = (row - self._history_first) // self.H
        if 0 <= index < len(self.piece_pipeline):
            item = self.times[index]
            if item[0] <= row < item[0] + item[1]:
                return self.piece_pipeline[index]
        return 0.0, 0.0

    def _object_labels(self, rows, edge_rows=None):
        d = rows[:, X0:X1].astype(np.int16) - self.full_bg[X0:X1].astype(
            np.int16)
        d -= _row_median(d[:, ::8])
        np.abs(d, out=d)
        # Сортировка ждёт эту вырезку: максимум по каналам срезами вместо
        # .any(axis=2) - 0,1 мс вместо 1,7.
        mask = ((np.maximum(np.maximum(d[..., 0], d[..., 1]), d[..., 2]) > TH)
                .astype(np.uint8) * 255)
        if edge_rows is not None:
            # A run of five adjacent foreground pixels also catches thin
            # remnants that disappear in the 3x3 opening. Ignore isolated noise.
            runs = cv2.erode(mask, np.ones((1, 5), np.uint8),
                             borderType=cv2.BORDER_CONSTANT, borderValue=0)
            edge_rows.extend(runs.any(axis=1))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.ker_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.ker_close)
        return cv2.connectedComponentsWithStats(mask, connectivity=8)

    def extract_objects(self, lo, hi):
        """
        Предметы серии строк [lo, hi) - по одному на каждый.

        В одной серии может ехать несколько предметов бок о бок: каждый
        вырезается отдельно, со своей рамкой по ширине - по ней выбирается
        клапан. Вырезка делается по маске на чёрном фоне, как в обучающей
        выборке.

        Возвращает (предметы, отсеяно у края). Предмет - словарь:
            x0, x1     столбцы сенсора, [x0, x1)
            row0, row1 абсолютные строки, [row0, row1)
            area       пикселей в маске
            crop       BGR, вне маски чёрное
            t_front    когда камера сняла передний край, или None
        """
        first = self._history_first
        start = max(first, lo - OBJECT_PAD)
        stop = min(self.total, hi + OBJECT_PAD)
        rows = self._rows(start, stop - start)

        if CENTER_VALVE_TIMING:
            from .stream_detector import set_center_time
        n, lab, st, centroids = self._object_labels(rows)
        found, at_edge = [], 0
        for i in range(1, n):
            x, y, w, h, area = (int(v) for v in st[i])
            if area < MIN_AREA:
                continue
            # Кончик соседней серии, попавший в запас сверху или снизу:
            # его середина лежит вне нашей серии, он сортируется в своей.
            if not lo <= start + y + h // 2 < hi:
                continue
            if x < EDGE_OLD or x + w > (X1 - X0) - EDGE_OLD:
                at_edge += 1                 # обрезан краем полосы
                continue
            m = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
            # Залить дыры внутри предмета: внешний контур целиком.
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
            filled = np.zeros_like(m)
            cv2.drawContours(filled, cnts, -1, 1, thickness=cv2.FILLED)
            crop = rows[y:y + h, X0 + x:X0 + x + w].copy()
            if MEDIAN_KERNEL > 1:
                # Та же медиана, что у снимка в take(): решётка двух рядов
                # сенсора убрана, и сеть видит предмет таким же, как на
                # снимках, по которым её учили.
                crop = cv2.medianBlur(crop, MEDIAN_KERNEL)
            crop[filled == 0] = 0
            if CROP_CORRECTION.mode != 'off':
                crop = CROP_CORRECTION.apply(crop, X0 + x, self.full_bg)
            obj = {
                "x0": X0 + x, "x1": X0 + x + w,
                "row0": start + y, "row1": start + y + h,
                "area": area, "crop": crop,
                "t_front": self.row_time(start + y),
                "cam_lag_ms": self.row_lag(start + y),
            }
            if CENTER_VALVE_TIMING:
                set_center_time(obj, start + float(centroids[i, 1]), self.row_time)
            found.append(obj)
        return found, at_edge

    def _rows(self, start, n):
        """n строк потока подряд, начиная с абсолютной строки start."""
        out = np.repeat(self.full_bg[None, :, :], n, axis=0)
        lo, hi = max(start, self._history_first), min(start + n, self.total)
        if lo >= hi:
            return out
        # Jump straight to the block that contains the requested first row.
        idx = (lo - self._history_first) // self.H
        while lo < hi and idx < len(self.pieces):
            piece = self.pieces[idx]
            base = self._history_first + idx * self.H
            end = min(hi, base + len(piece))
            if base <= lo < end:
                out[lo - start:end - start] = piece[lo - base:end - base]
                lo = end
            idx += 1
        return out

    def _snapshot_timings(self, start, stop):
        """Snapshot per-row timestamps with one deque lookup per camera block.

        This has exactly the same timestamp expression and row order as
        ``(row_time(row), row_lag(row))`` for every row, but does not search
        the same block twice for every pixel row. Called only from STREAM
        during snapshot creation; workers never read live camera history.
        """
        if not (self._history_first <= start <= stop <= self.total):
            return tuple((self.row_time(r), self.row_lag(r))
                         for r in range(start, stop))
        result = []
        row = start
        index = (start - self._history_first) // self.H
        while row < stop and index < len(self.times):
            origin, n, t_end, lag = self.times[index]
            if not origin <= row < origin + n:
                # Nonstandard/short piece: preserve the old exact behavior.
                return tuple((self.row_time(r), self.row_lag(r))
                             for r in range(start, stop))
            finish = min(stop, origin+n)
            result.extend((None if t_end is None else
                           t_end - (origin+n-r)/ROWS_PER_SEC, lag)
                          for r in range(row, finish))
            row = finish
            index += 1
        if row != stop:
            return tuple((self.row_time(r), self.row_lag(r))
                         for r in range(start, stop))
        return tuple(result)

    def _rows_band(self, start, n, x_left, x_right):
        """Copy only requested sensor columns from the fixed-size history.

        Same pixels as ``_rows(start, n)[:, x_left:x_right]``, including
        background filling for unavailable rows. The cut worker owns the
        returned array and cannot read mutable camera history later.
        """
        if not 0 <= x_left < x_right <= self.full_bg.shape[0]:
            raise ValueError('invalid column window')
        out = np.repeat(self.full_bg[None, x_left:x_right, :], n, axis=0)
        lo, hi = max(start, self._history_first), min(start + n, self.total)
        if lo >= hi:
            return out
        idx = (lo - self._history_first) // self.H
        while lo < hi and idx < len(self.pieces):
            piece = self.pieces[idx]
            origin = self._history_first + idx * self.H
            end = min(hi, origin + len(piece))
            if origin <= lo < end:
                out[lo-start:end-start] = piece[lo-origin:end-origin, x_left:x_right]
                lo = end
            idx += 1
        return out

    def _bg_fill(self, start, n):
        """
        n строк пустого фона на место абсолютных строк start.. Строка фона
        берётся той же чётности: два ряда сенсора отличаются по отклику,
        и при сдвиге чётности на стыке проступила бы решётка.
        """
        if self.bg_rows is None:
            return np.repeat(self.full_bg[None, :, :], n, axis=0)
        k = self.bg_rows.shape[0] & ~1               # чётное число строк
        idx = (np.arange(start, start + n)) % k
        return self.bg_rows[idx]

    def _matched_fill(self, real, start):
        """
        Пустой фон на место строк real, подогнанный по яркости.

        Строки фона сняты при калибровке, а подсветка с тех пор могла
        уплыть или мерцает. Тогда подложка выделяется полосой. Но в
        заменяемых строках чужой предмет занимает лишь часть ширины,
        остальное там - настоящая лента, снятая в тот же миг. Медиана
        отношения "как есть / фон" по ленте показывает, во сколько раз
        ярче была подсветка, и подложка умножается на это число построчно.
        """
        fill = self._bg_fill(start, real.shape[0]).astype(np.float32)
        r = real[:, X0:X1:8].astype(np.float32)
        f = fill[:, X0:X1:8]
        ok = f > 20
        ratio = np.where(ok, r / np.maximum(f, 1), np.nan)
        with warnings.catch_warnings():
            # Строка без светлых столбцов даёт пустую медиану - это не
            # ошибка, такую строку просто не подгоняем (множитель 1).
            warnings.simplefilter("ignore", RuntimeWarning)
            gain = np.nanmedian(ratio, axis=1, keepdims=True)  # (строки,1,3)
        gain = np.nan_to_num(gain, nan=1.0)
        return np.clip(fill * gain, 0, 255).astype(np.uint8)

    def _window(self, lo, hi):
        """
        Кадр FRAME_HEIGHT строк - сплошной кусок потока вокруг серии.

        Строки внутри кадра больше не пропускаются: именно пропуски
        разрезали предметы, которых детектор не видел, - от них оставалась
        половина, а линия стыка была видна. Теперь кадр непрерывен.

        Соседи, которые торчат за верхний или нижний край кадра, целиком
        заменяются записанным пустым фоном: сосед либо весь в кадре, либо
        его нет совсем, половинок не бывает. Сам объект не трогается,
        даже если по задетым строкам он слился с соседом.
        """
        touch = np.concatenate(self.touch)
        first = self.total - touch.size
        centre = (lo + hi) // 2
        start = centre - FRAME_HEIGHT // 2
        start = max(first, min(start, self.total - FRAME_HEIGHT)) & ~1
        frame = self._rows(start, FRAME_HEIGHT)

        t = touch[start - first:start - first + FRAME_HEIGHT]
        if t.size < FRAME_HEIGHT:
            t = np.concatenate([t, np.zeros(FRAME_HEIGHT - t.size, bool)])
        if TOUCH_DILATE:
            k = 2 * TOUCH_DILATE + 1
            t = np.convolve(t.astype(np.uint8), np.ones(k, np.uint8),
                            "same") > 0

        edges = np.diff(np.concatenate([[0], t.astype(np.int8), [0]]))
        starts = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1)

        # Строки самого объекта с запасом на кончики - их не трогаем.
        guard = TOUCH_DILATE + 2
        keep_lo = lo - start - guard
        keep_hi = hi - start + guard

        for a, b in zip(starts, ends):
            if a > 0 and b < FRAME_HEIGHT:
                continue                        # целиком в кадре
            parts = []
            if a < keep_lo:
                parts.append((a, min(b, keep_lo)))
            if b > keep_hi:
                parts.append((max(a, keep_hi), b))
            for p0, p1 in parts:
                if p0 < p1:
                    frame[p0:p1] = self._matched_fill(frame[p0:p1],
                                                      start + p0)
            if parts:
                self.replaced += 1
        return frame


# --------------------------------------------------------------------------
# Камера
# --------------------------------------------------------------------------

class LineCamera:
    tap = None                  # список: грабер копит сюда сырые порции
    dark2 = None                # (2, 2048, 3) uint8 - чёрное по рядам, или None
    flat2 = None                # (2, 2048, 3) float32 - выравнивание, или None
    _tiles = {}
    white_balance = DEFAULT_WHITE_BALANCE
    ccm = None                  # 3x3 float32 для BGR или None
    tap_max = FLAT_PIECES       # сколько порций копить в tap

    def __init__(self):
        self.ksj = None
        self.width = self.height = self.channels = 0
        self.sensor = None
        self._peak_profile = None     # медианы пустой ленты после dark / CCM
        self._peak_band = None
        self._peak_gain = None
        self.frames = queue.Queue(maxsize=QUEUE_SIZE)
        self._calibration_frames = None
        self.calibration_discarded = 0
        self.errors = {}
        self.capture_error = None
        self.capture_late = 0
        self.capture_timeout_ms = int(LINES / FIXED_RATE * 2000 + 5000)
        self.grabbed = 0
        self.dropped = 0
        self.gap_sum = self.gap_max = self.call_sum = 0.0
        # Порции, которые камера отдала не сразу, а из буфера драйвера:
        # сколько их и на сколько мс их время возврата позже съёмки.
        self.lag_n = self.lag_late = 0
        self.lag_sum = self.lag_max = 0.0
        self.gap_n = 0
        self.recoveries = 0
        self.sort_errors = 0
        self.objects = 0
        self.detector = None
        self.cut_queue = queue.Queue(maxsize=CUT_QUEUE_SIZE)
        self.cut_enqueued = 0
        self.cut_completed = 0
        self.cut_queue_full = 0
        self.cut_pending_max = 0
        self.cut_wait_max_ms = 0.0
        self.cut_wait_sum_ms = 0.0
        self.cut_wait_n = 0
        # Only detector assigns job IDs. Workers finish independently, but
        # callbacks are delivered in that original detector order.
        self._cut_delivery_lock = threading.Lock()
        self._cut_stats_lock = threading.Lock()
        self._cut_job_next = 0
        self._cut_delivery_next = 0
        self._cut_ready = {}
        self.cut_busy = 0
        self.cut_busy_max = 0
        self.cut_reorder_pending_max = 0
        self.cut_order_wait_n = 0
        self.cut_order_wait_sum_ms = 0.0
        self.cut_order_wait_max_ms = 0.0
        self.cut_profile_samples = {name: deque(maxlen=4096) for name in
            ('ВырОч', 'Выр', 'ВырПор', 'МаскаВыр', 'Морф', 'Компон', 'Кроп',
             'ВходCPP', 'ВызовCPP', 'ЭкспCPP', 'ОбъектыCPP', 'МетаCPP',
             'ОсвCPP', 'ПодгВырCPP')}
        self.snapshot_n = 0
        self.snapshot_sum_ns = 0
        self.snapshot_max_ns = 0
        # The detector thread updates the counters; the summary thread reads
        # a best-effort snapshot. All durations use perf_counter_ns.
        self.reset_pipeline_metrics()

        self._latest = None
        self._latest_id = 0
        self._wanted_after = 0
        try:
            self._batch_settings = BatchSettings.from_config(
                _flat_settings().get("capture_batch", {}), FRAME_HEIGHT)
        except ValueError as exc:
            raise CameraError(str(exc)) from exc
        self._batch = None
        self._lock = threading.Lock()
        self._running = False
        self._threads = []
        self._detector_ready = threading.Event()

        # График: плоские массивы R,G,B по пикселям, готовые к отправке.
        self._live_graph = None
        self._avg_graph = None
        self._avg_acc = None            # накопитель усреднения, float32
        self._graph_at = 0.0            # когда обновляли последний раз
        self._center_dip_band = None
        self._center_dip_active = False
        self._center_dip_samples = 0

    def reset_pipeline_metrics(self):
        """Start fresh timing counters for the next sorting session."""
        self.pipeline_pending_max = 0
        self.pipeline_metrics = {key: 0 for stage in
            ('cam_sdk', 'cam_host', 'cam_interval', 'cam_correct',
             'cam_queue', 'cam_age', 'graph', 'feed', 'feed_cpu')
            for key in (stage + '_n', stage + '_sum_ns', stage + '_max_ns')}

    def _measure_pipeline(self, stage, ns):
        data = self.pipeline_metrics
        data[stage + '_n'] += 1
        data[stage + '_sum_ns'] += ns
        data[stage + '_max_ns'] = max(data[stage + '_max_ns'], ns)

    def _update_graph(self, piece):
        """
        Готовит строку для графика. Вызывается не чаще GRAPH_PERIOD_SEC,
        чтобы не отнимать время у детекции.
        """
        now = time.monotonic()
        if now - self._graph_at < GRAPH_PERIOD_SEC:
            return
        self._graph_at = now

        # Камера отдаёт BGR, приложение ждёт R, G, B - разворачиваем каналы.
        # Среднее по всем строкам порции (оба ряда сенсора, 8-16 строк), а не
        # одна строка. Зелёный у этой камеры шумит от строки к строке вдвое
        # сильнее синего и вчетверо сильнее красного (--gain-sweep), и по
        # одной строке на графике он выглядел толстой полосой. Предмет в
        # порции график и так искажал бы - он для настройки по пустой ленте.
        line = piece.mean(axis=0)[:, ::-1].astype(np.float32)

        if self._avg_acc is None:
            self._avg_acc = line.copy()
        else:
            self._avg_acc += GRAPH_ALPHA * (line - self._avg_acc)

        def pack(arr):
            v = np.clip(arr * GRAPH_SCALE, 0, GRAPH_MAX)
            return v.reshape(-1).astype(np.uint16)

        self._live_graph = pack(line)
        self._avg_graph = pack(self._avg_acc)
        if LOG_CAMERA_CENTER_DIP:
            self._check_center_dip(line[:, 2])

    def _check_center_dip(self, blue):
        """Широкий провал на синем фоне: середина темнее обоих краёв."""
        band = valve_flat_band(blue.size)
        if band != self._center_dip_band:
            self._center_dip_band = band
            self._center_dip_samples = 0
        left, stop = band
        width = stop - left
        edge = width // 5
        if edge < 1:
            return
        third = width // 3
        left_level = float(np.median(blue[left:left + edge]))
        middle_level = float(np.median(blue[left + third:stop - third]))
        right_level = float(np.median(blue[stop - edge:stop]))
        reference = min(left_level, right_level)
        threshold = max(CENTER_DIP_MIN_DROP, reference * CENTER_DIP_MIN_FRACTION)
        dip = reference - middle_level >= threshold
        if dip == self._center_dip_active:
            self._center_dip_samples = 0
            return
        self._center_dip_samples += 1
        if self._center_dip_samples < CENTER_DIP_CONFIRM_SAMPLES:
            return

        self._center_dip_active = dip
        self._center_dip_samples = 0
        message = "ПРОВАЛ ЯРКОСТИ В ЦЕНТРЕ" if dip else "ПРОВАЛ ЯРКОСТИ В ЦЕНТРЕ ИСЧЕЗ"
        print(f"  камера: {message} | x={left}..{stop - 1} | "
              f"B слева={left_level:.1f}, центр={middle_level:.1f}, справа={right_level:.1f} (0..255)")

    # --- подключение ----------------------------------------------------

    def _load(self):
        path = os.path.join(SDK_DIR, LIB)
        if not os.path.exists(path):
            raise CameraError(f"нет библиотеки {path}")
        try:
            if sys.platform == "win32":
                os.add_dll_directory(SDK_DIR)
                ksj = WinDLL(path)
            else:
                ksj = CDLL(path)
        except OSError as e:
            raise CameraError(f"не загружается {path}: {e}")

        ksj.KSJ_ExposureTimeSet.argtypes = (c_int, c_float)
        ksj.KSJ_SetFixedFrameRateEx.argtypes = (c_int, c_float)
        ksj.KSJ_CaptureSetFieldOfViewEx.argtypes = (c_int,) * 7 + (c_ushort,)
        ksj.KSJ_CaptureSetTimeOut.argtypes = (c_int, c_uint)
        return ksj

    def _apply_settings(self, ksj):
        """Apply and verify the capture settings before using a frame buffer."""
        _check_sdk("KSJ_TriggerModeSet", ksj.KSJ_TriggerModeSet(IDX, TRIGGER_MODE))
        _check_sdk(f"KSJ_SetFixedFrameRateEx({FIXED_RATE:g})",
                   ksj.KSJ_SetFixedFrameRateEx(IDX, FIXED_RATE))
        _check_sdk(f"KSJ_ExposureTimeSet({EXPOSURE_MS * 1000:g} мкс)",
                   ksj.KSJ_ExposureTimeSet(IDX, EXPOSURE_MS))
        _check_sdk("KSJ_CaptureSetFieldOfViewEx", ksj.KSJ_CaptureSetFieldOfViewEx(
            IDX, 0, 0, SENSOR_WIDTH, SENSOR_ROWS, 0, 0, LINES))
        _check_sdk("KSJ_CaptureSetTimeOut",
                   ksj.KSJ_CaptureSetTimeOut(IDX, self.capture_timeout_ms))

        cfg = _flat_settings()
        gain = _gain_to_sdk(GAIN if cfg.get("gain") is None else cfg["gain"])
        black = cfg.get("black_level")
        segments = _read_sdk(ksj, "KSJ_AWAIBA_GetSegmentNum")
        if segments <= 0:
            raise CameraError(f"SDK вернул число сегментов {segments}")
        for seg in range(segments):
            _check_sdk(f"KSJ_AWAIBA_SetGain({seg}, {gain})",
                       ksj.KSJ_AWAIBA_SetGain(IDX, seg, gain))
            if black is None:
                _check_sdk(f"KSJ_AWAIBA_AutoBlackLevel({seg})",
                           ksj.KSJ_AWAIBA_AutoBlackLevel(IDX, seg))
            else:
                _check_sdk(f"KSJ_AWAIBA_SetBlackLevel({seg}, {black})",
                           ksj.KSJ_AWAIBA_SetBlackLevel(IDX, seg, int(black)))
        sens = cfg.get("sensitivity")
        if sens is not None:
            setter = getattr(ksj, "KSJ_SensitivitySetMode", None)
            if setter is None:
                raise CameraError("в SDK отсутствует KSJ_SensitivitySetMode")
            _check_sdk(f"KSJ_SensitivitySetMode({sens})", setter(IDX, int(sens)))

        shape = _capture_format(ksj, LINES)
        trigger = _read_sdk(ksj, "KSJ_TriggerModeGet")
        rate = _read_sdk(ksj, "KSJ_GetFixedFrameRateEx", value_type=c_float)
        exposure = _read_sdk(ksj, "KSJ_ExposureTimeGet", value_type=c_float)
        gains = [_read_sdk(ksj, "KSJ_AWAIBA_GetGain", seg) for seg in range(segments)]
        levels = [_read_sdk(ksj, "KSJ_AWAIBA_GetBlackLevel", seg) for seg in range(segments)]
        read_sens = _read_sdk(ksj, "KSJ_SensitivityGetMode") if sens is not None else None
        print(f"  камера: задано / SDK | trigger={TRIGGER_MODE}/{trigger}, "
              f"частота={FIXED_RATE:g}/{rate:.3f} считываний/с, "
              f"выдержка={EXPOSURE_MS * 1000:g}/{exposure * 1000:.2f} мкс, "
              f"порция={shape[0]}×{shape[1]}, {shape[2]} бит/пиксель, 8 бит/канал, "
              f"gain={gain}/{[255 - value for value in gains]} (SDK {gains}), "
              f"black_level={black}/{levels}, sensitivity={sens}/{read_sens}")

        if trigger != TRIGGER_MODE or not math.isclose(rate, FIXED_RATE, abs_tol=0.1):
            raise CameraError("SDK вернул другой режим триггера или частоту")
        # The SDK rounds the exposure to supported sensor increments.
        if not math.isfinite(exposure) or exposure <= 0 or abs(exposure - EXPOSURE_MS) > 0.005:
            raise CameraError(f"SDK вернул выдержку {exposure * 1000:.2f} мкс "
                              f"при заданных {EXPOSURE_MS * 1000:g} мкс")
        if any(value != 255 - gain for value in gains):
            raise CameraError(f"SDK вернул gain {gains}, ожидалось {255 - gain} по сегментам")
        if black is not None and any(value != int(black) for value in levels):
            raise CameraError(f"SDK вернул black_level {levels}, ожидалось {black} по сегментам")
        if sens is not None and read_sens != int(sens):
            raise CameraError(f"SDK вернул sensitivity={read_sens}, ожидалось {sens}")
        self.capture_rate = rate
        self.exposure_ms = exposure
        return gain, segments, shape

    def _cycle_gain_on_open(self, gain, segments):
        """Run the tested gain transition before publishing captured rows."""
        ksj = self.ksj
        native = self.native_capture
        shape = (self.height, self.width, self.channels)
        buf = None if native else create_string_buffer(
            self.width * self.height * self.channels)

        def drain():
            # Keep reading while the camera settles, as in --startup-gain-check.
            deadline = time.perf_counter() + 0.25
            last = None
            errors = {}
            while time.perf_counter() < deadline:
                if native:
                    rc, frame = native.acquire(IDX, shape)
                else:
                    rc = ksj.KSJ_CaptureRgbData(IDX, buf)
                    if rc == 0:
                        frame = np.frombuffer(buf, np.uint8).reshape(shape).copy()
                if rc != 0:
                    if rc not in DISCARD_FRAME_CODES:
                        _check_sdk("KSJ_CaptureRgbData при смене gain", rc)
                    errors[rc] = errors.get(rc, 0) + 1
                else:
                    last = frame
            if errors:
                print(f"  камера: ошибки захвата во время смены усиления {errors}")
            if last is None:
                raise CameraError("нет кадров во время смены усиления")
            return last

        def set_gain(value):
            for seg in range(segments):
                _check_sdk(f"KSJ_AWAIBA_SetGain({seg}, {value})",
                           ksj.KSJ_AWAIBA_SetGain(IDX, seg, value))

        before = drain()
        temporary = 255 if gain < 255 else 0
        try:
            set_gain(temporary)
            drain()
        except (Exception, KeyboardInterrupt):
            try:
                set_gain(gain)
            except CameraError as exc:
                print(f"  камера: после сбоя не восстановилось усиление: {exc}")
            raise
        set_gain(gain)
        gains = [_read_sdk(ksj, "KSJ_AWAIBA_GetGain", seg) for seg in range(segments)]
        if any(value != 255 - gain for value in gains):
            raise CameraError(f"после цикла SDK вернул gain {gains}, ожидалось {255 - gain}")
        after = drain()
        bgr_before = before[:, X0:X1].mean(axis=(0, 1)).round(1).tolist()
        bgr_after = after[:, X0:X1].mean(axis=(0, 1)).round(1).tolist()
        print(f"  камера: цикл усиления {gain} → {temporary} → {gain}; "
              f"B G R до {bgr_before}, после {bgr_after}")

    def _initialize_sdk(self, ksj):
        if self.ksj is not None:
            raise CameraError("камера уже открыта")
        _check_sdk("KSJ_Init", ksj.KSJ_Init())
        self.ksj = ksj
        self.capture_error = None
        try:
            count = ksj.KSJ_DeviceGetCount()
            if count < 0:
                _check_sdk("KSJ_DeviceGetCount", count)
            if count <= IDX:
                raise CameraError(f"камера {IDX} не найдена (устройств: {count})")

            # Linux KSJ_Init opens the USB devices. KSJ_Open can try to open
            # them a second time and fail even when capture is available.
            if sys.platform == "win32" and hasattr(ksj, "KSJ_Open"):
                ksj.KSJ_Open(IDX)
        except (Exception, KeyboardInterrupt):
            self.close()
            raise

    def open(self):
        ksj = self._load()
        backend = (_LOG_CONFIG.get("camera") or {}).get("capture_backend", "python")
        native = None
        if backend == "cpp":
            from .backends.cpp_capture_backend import NativeCapture
            native = NativeCapture(ksj)
        elif backend != "python":
            raise CameraError(f"неизвестный camera.capture_backend: {backend!r}")
        print(f"  камера: захват backend={backend}, SDK={os.path.join(SDK_DIR, LIB)}")
        self._initialize_sdk(ksj)
        self.native_capture = native
        try:
            gain, segments, shape = self._apply_settings(ksj)
            self.width, self.height, bits = shape
            self.channels = bits // 8
            if self.native_capture and bits != 24:
                raise CameraError(f"C++ захват ожидает BGR24, SDK вернул {bits} бит")

            self.piece_sec = LINES / self.capture_rate
            self.group = max(1, -(-PROC_ROWS // self.height))
            self.chunk_rows = self.height * self.group
            print(f"  камера: порция {self.width}x{self.height} "
                  f"({self.piece_sec*1000:.3f} мс), "
                  f"{self.capture_rate * SENSOR_ROWS:.0f} строк/с"
                  + (f", детектору блоками по {self.group} порции "
                     f"({self.chunk_rows} строк)" if self.group > 1 else ""))
            if _flat_settings().get("gain_cycle_on_open") is True:
                self._cycle_gain_on_open(gain, segments)
        except (Exception, KeyboardInterrupt):
            self.close()
            raise

    def close(self):
        self._running = False
        deadline = time.monotonic() + self.capture_timeout_ms / 1000 + 1.0
        for thread in self._threads:
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
        self._threads = [thread for thread in self._threads if thread.is_alive()]
        if self._threads:
            names = ", ".join(thread.name for thread in self._threads)
            raise CameraError(f"SDK оставлен открытым, ожидаются потоки: {names}")
        if self.ksj is not None:
            if sys.platform == "win32" and hasattr(self.ksj, "KSJ_Close"):
                self.ksj.KSJ_Close(IDX)
            _check_sdk("KSJ_UnInit", self.ksj.KSJ_UnInit())
            self.ksj = None

    # --- потоки ---------------------------------------------------------

    def _grabber(self):
        try:
            self._capture_loop()
        except Exception as exc:
            self.capture_error = str(exc) or type(exc).__name__
            self._running = False
            print(f"  камера: захват остановлен: {self.capture_error}")
            raise

    def _capture_loop(self):
        ksj = self.ksj
        native = self.native_capture
        shape = (self.height, self.width, self.channels)
        buf = None if native else create_string_buffer(self.width * self.height * self.channels)
        seq = 0
        skip = SKIP_PIECES
        last_end = last_success = None
        gap_pending = recovering = False
        last_good_piece = None
        level_check = False
        piece_sec = self.piece_sec
        prev_true = None
        acc, acc_lag = [], 0.0
        while self._running:
            t0 = time.perf_counter()
            host = t0 - last_end if last_end is not None else 0.0
            if native:
                rc, piece = native.acquire(IDX, shape)
            else:
                rc = ksj.KSJ_CaptureRgbData(IDX, buf)
            last_end = time.perf_counter()
            t_end = time.monotonic()
            if not self._running:
                break
            call = last_end - t0
            if host and not skip:
                self.gap_sum += host * 1000
                self.gap_n += 1
                self.gap_max = max(self.gap_max, host * 1000)
                self.call_sum += call * 1000
            self._measure_pipeline("cam_sdk", int(call * 1e9))
            if host:
                self._measure_pipeline("cam_host", int(host * 1e9))

            if rc != 0:
                if self.sensor is not None:
                    self.sensor.reset()
                prev_true = None
                acc.clear()
                if not gap_pending:
                    seq += 1
                    gap_pending = True
                self.errors[rc] = self.errors.get(rc, 0) + 1
                if self.errors[rc] in (1, 10, 100, 1000):
                    print(f"  камера: ошибка захвата {rc} "
                          f"(всего {self.errors[rc]})")
                # Bad sensor frame, invalid transfer or empty frame. The SDK
                # calls for dropping this frame and continuing the capture.
                if rc in DISCARD_FRAME_CODES:
                    continue
                if recovering:
                    raise CameraError(f"после восстановления снова ошибка SDK {rc}")

                print(f"  камера: проверка настроек после ошибки SDK {rc}")
                _, _, actual_shape = self._apply_settings(ksj)
                if actual_shape != (self.width, self.height, self.channels * 8):
                    raise CameraError(f"после сбоя изменился формат порции: {actual_shape}")
                skip = SKIP_PIECES
                recovering = True
                continue

            if last_success is not None:
                interval = last_end - last_success
                self._measure_pipeline("cam_interval", int(interval * 1e9))
                if interval > piece_sec * 1.5:
                    self.capture_late += 1
                    if self.capture_late in (1, 10, 100, 1000):
                        print(f"  камера: интервал успешных захватов {interval * 1000:.3f} мс "
                              f"при периоде {piece_sec * 1000:.3f} мс "
                              f"(всего длинных {self.capture_late}), "
                              f"последний вызов SDK {call * 1000:.3f} мс, "
                              f"пауза до вызова {host * 1000:.3f} мс")
            last_success = last_end

            # Первые порции после открытия или восстановления нестабильны.
            if skip:
                prev_true = None
                skip -= 1
                if skip == 0:
                    print(f"  камера: пропущено {SKIP_PIECES} порций на прогрев")
                continue
            gap_pending = False
            if recovering:
                recovering = False
                level_check = True
                self.recoveries += 1
                print(f"  камера: после ошибки настройки подтверждены, "
                      f"захват восстановлен ({self.recoveries})")

            # Когда порция снята на самом деле. Камера снимает по своим
            # часам, ровно раз в piece_sec, а не когда её спросили. Если
            # поток захвата задержался (Python отдал процессор другому
            # потоку), готовые порции копятся в драйвере, и следующие
            # вызовы возвращают их сразу, одну за другой. Время возврата
            # у них - "сейчас", а сняты они раньше, и предмет считался
            # прошедшим под камерой позже, чем на самом деле: клапан
            # открывался с опозданием на эту величину, разным для разных
            # предметов. Отличаем такие порции по длительности вызова:
            # свежую камера ждёт почти всю порцию, накопленную отдаёт
            # сразу. Свежая - время возврата и есть время съёмки, у
            # накопленной оно на одну порцию позже предыдущей.
            if (prev_true is None or call >= piece_sec * 0.5
                    or t_end < prev_true + piece_sec):
                t_true = t_end
            else:
                t_true = prev_true + piece_sec
            prev_true = t_true
            lag = (t_end - t_true) * 1000
            self.lag_n += 1
            self.lag_sum += lag
            self.lag_max = max(self.lag_max, lag)
            if lag > piece_sec * 1000:
                self.lag_late += 1

            self.grabbed += 1
            if native:
                piece = native.chronological(piece, FLIP_PIECES)
            else:
                piece = np.frombuffer(buf, np.uint8).reshape(
                    self.height, self.width, self.channels)
                # Камера отдаёт строки порции в обратном порядке: сверху самая
                # свежая. Без переворота время внутри порции идёт снизу вверх,
                # а от порции к порции - сверху вниз, и предмет на стыке
                # распадается на две половинки в 256 строках друг от друга.
                # Перевернув порцию, получаем сплошной поток сверху вниз.
                piece = (piece[::-1] if FLIP_PIECES else piece).copy()

            # Порции владеют своим буфером. Считаем яркость только при
            # восстановлении, пока доступны сырые порции до и после сбоя.
            if level_check:
                level_check = False
                was = "?"
                if last_good_piece is not None:
                    before = last_good_piece[::16, X0:X1:16].mean(axis=(0, 1))
                    was = " ".join(f"{v:.0f}" for v in before)
                level = piece[::16, X0:X1:16].mean(axis=(0, 1))
                now = " ".join(f"{v:.0f}" for v in level)
                print(f"  камера: яркость ленты B G R до сбоя {was}, "
                      f"после восстановления {now}")
            else:
                last_good_piece = piece
            tap = self.tap
            if tap is not None and len(tap) < self.tap_max:
                tap.append(piece)           # калибровка: сырые порции
            acc.append(piece)
            acc_lag = max(acc_lag, lag) if len(acc) > 1 else lag
            if len(acc) < self.group:
                continue
            piece = acc[0] if len(acc) == 1 else np.concatenate(acc)
            lag = acc_lag
            acc = []
            seq += 1
            process_started = time.perf_counter_ns()
            if self.sensor is None:
                piece = self.process(piece)
            else:
                piece = self.process(piece, stream=True)
                delay_sec = self.sensor.delay * piece_sec / self.height
                t_true -= delay_sec
                lag += delay_sec * 1000
            self._measure_pipeline("cam_correct", time.perf_counter_ns() - process_started)
            calibration = self._calibration_frames
            rec = diag.current() if calibration is None else None
            if rec is not None:
                try:
                    rec.capture(seq, piece, t_true, lag, t_end)
                except Exception as e:
                    rec.error(e)
            output = self.frames if calibration is None else calibration
            try:
                output.put_nowait((seq, piece, t_true, lag, time.perf_counter_ns()))
            except queue.Full:
                if calibration is not None:
                    self.calibration_discarded += 1
                else:
                    self.dropped += 1
                    if self.dropped in (1, 10, 100, 1000):
                        print(f"  камера: очередь детектора заполнена, "
                              f"блок потерян (всего {self.dropped})")

    def _detector(self, background):
        if STREAM_TRACKING:
            from .stream_detector import make_stream_detector
    
            detector_cls = make_stream_detector(
                ObjectDetector,
                globals()
            )
        else:
            detector_cls = ObjectDetector
    
        det = detector_cls(
            background,
            self.chunk_rows,
            getattr(self, "bg_rows", None)
        )
    
        self.detector = det
        det.batch_enabled = self._batch_settings is not None
        print(f"  буфер {det.buf_pieces} порций = "
              f"{det.buf_pieces * self.chunk_rows} строк "
              f"({det.buf_pieces * self.chunk_rows / ROWS_PER_SEC * 1000:.0f} мс), "
              f"серия рвётся на {GAP_ROWS} пустых строках")
        det.on_run = lambda lo, hi: self._on_run(det, lo, hi)
        expected = None
        self._calibration_frames = None
        print(f"  камера: блоков, пропущенных при подготовке фона: "
              f"{self.calibration_discarded}")
        self._detector_ready.set()
        while self._running:
            try:
                seq, piece, t_end, lag, queued_ns = self.frames.get(timeout=1.0)
            except queue.Empty:
                continue
            # Read as soon as possible after get(): otherwise graph/STREAM
            # computation would be mistakenly charged to camera queue wait.
            detector_start_ns = time.perf_counter_ns()
            queue_wait_ns = max(0, detector_start_ns - queued_ns)
            camera_age_ns = max(0, int((time.monotonic() - t_end) * 1e9)) if t_end is not None else 0
            pending = self.frames.qsize()
            if PIPELINE_TIMING:
                self._measure_pipeline('cam_queue', queue_wait_ns)
                self._measure_pipeline('cam_age', camera_age_ns)
                self.pipeline_pending_max = max(self.pipeline_pending_max, pending)
            det._source_queue_wait_ms = queue_wait_ns / 1e6
            det._source_camera_age_ms = camera_age_ns / 1e6

            if expected is not None and seq != expected:
                det.note_gap()
                if det.gaps in (1, 10, 100):
                    print(f"  камера: разрыв потока, пропущено "
                          f"{seq - expected} порций подряд "
                          f"(всего разрывов {det.gaps}); "
                          f"от пяти подряд объект теряется")
            expected = seq + 1
            graph_start_ns = time.perf_counter_ns() if PIPELINE_TIMING else 0
            self._update_graph(piece)
            if PIPELINE_TIMING:
                self._measure_pipeline('graph', time.perf_counter_ns() - graph_start_ns)
            det.frames_enabled = _object_sink is None
            batch = self._batch if det.frames_enabled else None
            det.batch = batch
            if not _detect_enabled:
                if getattr(det, "_stream_mode", False):
                    det.reset_stream()
            
                continue

            rec = diag.current()
            det._diag_rec = rec
            det._diag_entry = None
            if rec is not None and not det.frames_enabled:
                try:
                    det._diag_entry = rec.detector_piece(seq, det.total)
                except Exception as e:
                    rec.error(e)
            feed_start_ns = time.perf_counter_ns() if PIPELINE_TIMING else 0
            feed_cpu_start_ns = time.thread_time_ns() if PIPELINE_TIMING else 0
            feed_start_mono_ns = time.monotonic_ns() if PIPELINE_TIMING else 0
            feed_row0 = det.total
            try:
                results = det.feed(piece, t_end, lag)
            finally:
                if PIPELINE_TIMING:
                    feed_end_ns = time.perf_counter_ns()
                    feed_cpu_ns = time.thread_time_ns() - feed_cpu_start_ns
                    self._measure_pipeline('feed', feed_end_ns - feed_start_ns)
                    self._measure_pipeline('feed_cpu', feed_cpu_ns)
                    if (STREAM_WARN_MS > 0 and not det.frames_enabled
                            and feed_end_ns - feed_start_ns >= STREAM_WARN_MS * 1e6):
                        feed_end_mono_ns = time.monotonic_ns()
                        print(f"  STREAM FEED ДОЛГО: seq={seq} row0={feed_row0} "
                              f"wall_ms={(feed_end_ns - feed_start_ns)/1e6:.2f} "
                              f"cpu_ms={feed_cpu_ns/1e6:.2f} "
                              f"cam_queue_ms={queue_wait_ns/1e6:.2f} pending={pending} "
                              f"mono_start_ns={feed_start_mono_ns} "
                              f"mono_end_ns={feed_end_mono_ns}")
            for frame in results:
                with self._lock:
                    if det.batch_enabled and batch is not self._batch:
                        continue
                    self.objects += 1
                    self._latest = frame
                    self._latest_id = self.objects
                print(f"  камера: объект {self.objects}, "
                      f"кадр {frame.shape[1]}x{frame.shape[0]}")

    def _emit_cut(self, det, sink, t_found, t_cut_start, objs, at_edge, entry,
                  capture_ctx=None, snapshot_ms=0.0, snapshot_cpu_ms=0.0,
                  queued_at=None, completed_at=None, job_id=None, cut_profile=None):
        # t_cut_end = time the object becomes visible to the NPU queue.
        # completed_at = earlier end of actual extraction (can wait for order).
        t_cut_end = time.monotonic()
        if completed_at is None:
            completed_at = t_cut_end
        order_ms = max(0.0, (t_cut_end - completed_at) * 1000)
        for i, o in enumerate(objs, 1):
            o['t_found'] = t_found
            o['t_cut_end'] = t_cut_end
            o['cut_ms'] = (completed_at - t_cut_start) * 1000
            o['cut_order_wait_ms'] = order_ms
            if job_id is not None:
                o['cut_job_id'] = job_id
                o['cut_component_id'] = i
            # In async mode, exclude snapshot time from the worker queue wait.
            # Previously ВырОч was measured from t_found and included the
            # snapshot; this split makes the actual bottleneck visible.
            o['cut_wait_ms'] = max(0, (t_cut_start - (queued_at or t_found)) * 1000)
            if PIPELINE_TIMING:
                o['cut_started_at'] = t_cut_start
                o['cut_finished_at'] = completed_at
                o['cut_profile'] = cut_profile
                o['snapshot_ms'] = snapshot_ms
                o['snapshot_cpu_ms'] = snapshot_cpu_ms
                if capture_ctx is not None:
                    o['camera_queue_ms'], o['camera_age_ms'] = capture_ctx[:2]
                    if len(capture_ctx) >= 4:
                        o['camera_finish_queue_ms'] = capture_ctx[2]
                        o['camera_finish_age_ms'] = capture_ctx[3]
            if entry is not None:
                o['_diag_entry'] = entry
        sink(objs, at_edge)

    def _run_cut_sync(self, det, sink, lo, hi, t_found, capture_ctx=None):
        try:
            objs, at_edge = det.extract_objects(lo, hi)
            for o in objs:
                o['t_last'] = det.row_time(o['row1'] - 1)
            self._emit_cut(det, sink, t_found, t_found, objs, at_edge,
                           getattr(det, '_diag_entry', None), capture_ctx)
        except Exception:
            self._cut_error()

    def _cut_error(self):
        self.sort_errors += 1
        if self.sort_errors in (1, 10, 100, 1000):
            print(f"  камера: ошибка при вырезке предметов "
                  f"(всего {self.sort_errors}):")
            traceback.print_exc()

    def _record_cut_profile(self, snap, wait_ms, cut_ms, order_ms):
        """Short locked updates for diagnostics; never hold lock around CV."""
        d = snap.get('cut_profile', {})
        with self._cut_stats_lock:
            for key, v in (('ВырОч', wait_ms), ('Выр', cut_ms),
                           ('ВырПор', order_ms),
                           ('МаскаВыр', d.get('mask_ms', 0)),
                           ('Морф', d.get('morph_ms', 0)),
                           ('Компон', d.get('components_ms', 0)),
                           ('Кроп', d.get('crop_ms', 0))):
                self.cut_profile_samples[key].append(v)
            for key, label in (('bridge_prep_ms', 'ВходCPP'),
                               ('bridge_call_ms', 'ВызовCPP'),
                               ('bridge_export_ms', 'ЭкспCPP'),
                               ('bridge_objects_ms', 'ОбъектыCPP'),
                               ('bridge_metadata_ms', 'МетаCPP'),
                               ('bridge_cleanup_ms', 'ОсвCPP'),
                               ('cut_prepare_ms', 'ПодгВырCPP')):
                if key in d:
                    self.cut_profile_samples[label].append(d[key])
            self.cut_order_wait_n += 1
            self.cut_order_wait_sum_ms += order_ms
            self.cut_order_wait_max_ms = max(self.cut_order_wait_max_ms, order_ms)

    def _publish_cut(self, job_id, payload):
        """Deliver extracted regions in detection order, including failures.

        Only the short callback/hand-off is serialized; OpenCV cropping runs
        concurrently. Missing or failed jobs publish an empty completion, so
        no later job can wait forever for a missing sequence number.
        """
        with self._cut_delivery_lock:
            self._cut_ready[job_id] = payload
            self.cut_reorder_pending_max = max(self.cut_reorder_pending_max,
                                               len(self._cut_ready))
            while self._cut_delivery_next in self._cut_ready:
                data = self._cut_ready.pop(self._cut_delivery_next)
                self._cut_delivery_next += 1
                if data is None:
                    continue
                (det, sink, snap, t_found, t_start, finished,
                 objs, at_edge, enqueued_at, capture_ctx,
                 snap_ms, snap_cpu_ms, wait_ms, inline) = data
                order_ms = max(0.0, (time.monotonic() - finished) * 1000)
                self._record_cut_profile(snap, wait_ms,
                                         (finished - t_start) * 1000, order_ms)
                try:
                    self._emit_cut(det, sink, t_found, t_start,
                                   objs, at_edge, snap['diag_entry'], capture_ctx,
                                   snap_ms, snap_cpu_ms, enqueued_at,
                                   completed_at=finished, job_id=self._cut_delivery_next,
                                   cut_profile=snap.get('cut_profile'))
                    if not inline:
                        self.cut_completed += 1
                except Exception:
                    self._cut_error()

    def _cut_worker(self):
        """Independent morphology/cropping with ordered publication to NPU."""
        while self._running or not self.cut_queue.empty():
            try:
                (job_id, det, sink, snap, t_found, enqueued_at, capture_ctx,
                 snap_ms, snap_cpu_ms) = self.cut_queue.get(timeout=.2)
            except queue.Empty:
                continue
            with self._cut_stats_lock:
                self.cut_busy += 1
                self.cut_busy_max = max(self.cut_busy_max, self.cut_busy)
            try:
                t_cut_start = time.monotonic()
                wait_ms = max(0, (t_cut_start - enqueued_at) * 1000)
                with self._cut_stats_lock:
                    self.cut_wait_sum_ms += wait_ms
                    self.cut_wait_n += 1
                    self.cut_wait_max_ms = max(self.cut_wait_max_ms, wait_ms)
                objs, at_edge = det.extract_snapshot(snap)
                completed = time.monotonic()
                self._publish_cut(job_id, (det, sink, snap, t_found,
                                   t_cut_start, completed, objs, at_edge,
                                   enqueued_at, capture_ctx, snap_ms,
                                   snap_cpu_ms, wait_ms, False))
            except Exception:
                self._cut_error()
                self._publish_cut(job_id, None)
            finally:
                with self._cut_stats_lock:
                    self.cut_busy -= 1
                self.cut_queue.task_done()

    def _on_run(self, det, lo, hi):
        """Completed TRACK: copy its lines promptly; crop in another thread.

        The snapshot *owns* the RGB rows and timestamps. A worker never reads
        the mutable camera history or the current diagnostic entry.
        """
        target = _object_sink
        if target is None:
            return
        sink, npu_size = target
        t_found = time.monotonic()
        track = getattr(det, '_current_track', None)
        capture_ctx = (*det.row_pipeline(track.last if track is not None else hi-1),
                       det._source_queue_wait_ms, det._source_camera_age_ms)
        if not (CUT_ASYNC and STREAM_TRACKING and track is not None):
            self._run_cut_sync(det, sink, lo, hi, t_found, capture_ctx)
            return
        try:
            snap_start_ns = time.perf_counter_ns()
            cpu_start_ns = time.thread_time_ns() if PIPELINE_TIMING else 0
            snap = det.snapshot_track(lo, hi)
            snap_end_ns = time.perf_counter_ns()
            snap_ms = (snap_end_ns - snap_start_ns) / 1e6
            snap_cpu_ms = ((time.thread_time_ns() - cpu_start_ns) / 1e6
                           if PIPELINE_TIMING else 0.0)
            self.snapshot_n += 1
            self.snapshot_sum_ns += snap_end_ns - snap_start_ns
            self.snapshot_max_ns = max(self.snapshot_max_ns,
                                       snap_end_ns - snap_start_ns)
            if snap is None:
                return
            if npu_size is not None:
                snap['npu_size'] = npu_size
            job_id = self._cut_job_next
            self._cut_job_next += 1
            enqueued_at = time.monotonic()
            try:
                self.cut_queue.put_nowait((job_id, det, sink, snap, t_found,
                                           enqueued_at, capture_ctx,
                                           snap_ms, snap_cpu_ms))
                self.cut_enqueued += 1
                self.cut_pending_max = max(self.cut_pending_max,
                                           self.cut_queue.qsize())
            except queue.Full:
                # Never silently discard a physical grain. Emergency inline
                # cropping can increase latency, but preserves the object.
                self.cut_queue_full += 1
                if self.cut_queue_full in (1, 10, 100):
                    print(f'  камера: очередь вырезания заполнена '
                          f'({self.cut_queue_full}); резервная синхронная вырезка')
                t0 = time.monotonic()
                try:
                    objs, at_edge = det.extract_snapshot(snap)
                    finished = time.monotonic()
                    self._publish_cut(job_id, (det, sink, snap, t_found,
                                      t0, finished, objs, at_edge,
                                      enqueued_at, capture_ctx, snap_ms,
                                      snap_cpu_ms, 0.0, True))
                except Exception:
                    self._cut_error()
                    self._publish_cut(job_id, None)
        except Exception:
            self._cut_error()

    # --- фон ------------------------------------------------------------

    def _collect_background(self, frames):
        """
        Медиана строк пустой ленты, на всю ширину сенсора.
        Полоса поиска X0..X1 получается из неё срезом, поэтому
        рассогласования ширины быть не может.
        """
        def read_piece():
            deadline = time.monotonic() + self.piece_sec * 6 + 10
            while self._running:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    return frames.get(timeout=min(0.1, remaining))[1]
                except queue.Empty:
                    pass
            raise CameraError(self.capture_error or "камера не отдаёт данные при сборе фона")

        want = (self.width, self.channels)
        bg_file = calibration_input(BG_FILE)
        bg_rows_file = bg_file.with_name(BG_ROWS_FILE.name)
        if self.sensor is not None:
            print(f"  камера: новый фон в памяти для {self.sensor.mode}")
        elif self._peak_gain is not None:
            # Даже при малом среднем расхождении старый фон может быть
            # снят с другими коэффициентами или границами рабочей полосы.
            print("  камера: переснимаю фон с выравниванием peak")
        elif bg_file.is_file():
            bg = np.load(bg_file)
            if bg.shape != want:
                print(f"  фон в {bg_file} имеет форму {bg.shape}, "
                      f"ожидалась {want}; пересобираю")
            else:
                # Форма сошлась - проверяем, что фон ещё и похож на то, что
                # камера видит сейчас. Усиление, выдержка и свет меняются, а
                # файл остаётся; разошедшийся фон ломает и детекцию, и сборку
                # кадра, причём молча. Дешевле пересобрать, чем ловить потом.
                # В очереди лежат пары (номер порции, строки) - номер нужен
                # детектору, чтобы замечать разрывы потока.
                piece = read_piece()
                now = np.median(piece, axis=0).astype(np.int16)
                diff = np.abs(now - bg.astype(np.int16))[X0:X1].mean()
                if diff <= BG_MAX_DRIFT:
                    print(f"  фон загружен из {bg_file} "
                          f"(расхождение {diff:.1f} уровня)")
                    self.bg_rows = None
                    if bg_rows_file.is_file():
                        r = np.load(bg_rows_file)
                        if r.ndim == 3 and r.shape[1:] == want:
                            self.bg_rows = r
                    if self.bg_rows is None:
                        print(f"  строк фона ({bg_rows_file})"
                              f" нет - соседей буду заменять медианным "
                              f"фоном; чтобы были настоящие строки, удалите "
                              f"{bg_file} и пересоберите")
                    return bg.astype(np.uint8)
                print(f"  фон из {bg_file} разошёлся с картинкой на "
                      f"{diff:.1f} уровня (порог {BG_MAX_DRIFT}); пересобираю")

        print(f"  держите ленту пустой, собираю {BG_ROWS} строк фона...")
        rows = 0
        cal = []
        while rows < BG_ROWS:
            piece = read_piece()
            cal.append(piece)
            rows += piece.shape[0]
        rows_bg = np.vstack(cal)[:BG_ROWS]
        bg = np.median(rows_bg, axis=0).astype(np.uint8)
        if self.sensor is not None:
            self.bg_rows = rows_bg
            return bg
        CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)
        np.save(BG_FILE, bg)
        np.save(BG_ROWS_FILE, rows_bg)
        self.bg_rows = rows_bg
        print(f"  фон снят: {np.round(bg[X0:X1].mean(axis=0), 1)}, "
              f"сохранён в {BG_FILE}")
        return bg

    # --- публичный интерфейс --------------------------------------------

    @property
    def flat_active(self):
        return self.flat2 is not None or self._peak_gain is not None

    def process(self, piece, *, stream=False):
        """
        Вычесть чёрное, применить fixed-выравнивание, баланс белого и CCM.
        Peak-выравнивание выполняется после цветовых поправок в полосе HMI.
        Снимок (--snap) и детектор используют одни и те же поправки.
        """
        if self.sensor is not None:
            piece = self.sensor.apply(piece, stream=stream)
        piece = self.process_color(piece)
        if self.sensor is not None and self.sensor.output_rgb:
            piece = self.sensor.align_output(piece, stream=stream)
        return piece

    def process_color(self, piece):
        """Common colour stage for production and comparisons of the same SDK data."""
        raw = piece
        n = piece.shape[0]
        if self.dark2 is not None:
            piece = cv2.subtract(piece, self._tile("dark", self.dark2, n))
        if self.flat2 is not None:
            # По коэффициенту на столбец, канал и ряд сенсора, с насыщением
            # в 0..255. cv2 делает это в своих потоках, ~0,1 мс на блок.
            piece = cv2.multiply(piece, self._tile("flat", self.flat2, n),
                                 dtype=cv2.CV_8U)
        if self.ccm is not None:
            # Множители WB учтены в столбцах CCM, чтобы округлять один раз.
            piece = cv2.transform(piece, self.ccm)
        elif self.white_balance != DEFAULT_WHITE_BALANCE:
            r, g, b = self.white_balance
            piece = cv2.multiply(piece, (b, g, r, 0.0))
        if self._peak_profile is not None:
            band = valve_flat_band(piece.shape[1])
            if band != self._peak_band:
                self._refresh_peak_flat(band)
            if self._peak_gain is not None:
                if piece is raw:
                    piece = piece.copy()   # сырые строки могут храниться в tap
                left, stop = band
                view = piece[:, left:stop]
                cv2.multiply(view, self._tile("flat_peak", self._peak_gain, n),
                             dst=view, dtype=cv2.CV_8U)
        return piece

    def _refresh_peak_flat(self, band):
        self._peak_band = band
        self._tiles.clear()
        try:
            target, self._peak_gain = peak_flat_gain(
                self._peak_profile, band, self._peak_max_gain)
        except ValueError as exc:
            self._peak_gain = None
            print(f"  камера: выравнивание peak выключено ({exc})")
            return
        print(f"  камера: выравнивание peak, x={band[0]}..{band[1] - 1}, "
              f"цель {target:.1f} (на графике {target * GRAPH_SCALE:.0f})")

    def _tile(self, name, two, n):
        """(2, ширина, 3) -> (n, ширина, 3): ряды сенсора через строку."""
        key = (name, n)
        t = self._tiles.get(key)
        if t is None:
            t = np.ascontiguousarray(two[np.arange(n) % 2])
            self._tiles[key] = t
        return t

    def _set_color(self, white_balance, matrix):
        if (not isinstance(white_balance, (list, tuple)) or len(white_balance) != 3
                or any(type(gain) not in (int, float) or not 0.01 <= gain <= 5
                       for gain in white_balance)):
            raise CameraError("camera.white_balance: нужны три множителя R G B от 0.01 до 5")
        gains = tuple(float(gain) for gain in white_balance)
        if gains != DEFAULT_WHITE_BALANCE and self.channels != 3:
            raise CameraError("camera.white_balance: нужен трёхканальный захват")
        rgb = transform = None
        if matrix is not None:
            rgb = np.asarray(matrix, dtype=np.float32).reshape(3, 3)
            weighted = rgb * gains
            transform = np.ascontiguousarray(weighted[::-1, ::-1], dtype=np.float32)
        self.white_balance = gains
        self.ccm = transform
        return rgb

    def _load_color(self, cfg):
        """Загрузить темновую и цветовые поправки из секции camera."""
        try:
            sensor = SensorCorrection(cfg.get("sensor_correction", {}), self.width, self.height)
        except ValueError as exc:
            raise CameraError(f"camera.sensor_correction: {exc}") from exc
        self.sensor = None if sensor.mode == "off" else sensor
        if self.sensor is not None:
            if self.channels != 3 or self.height % 2:
                raise CameraError("sensor_correction: нужны пары строк BGR24")
            print(f"  камера: sensor_correction={sensor.mode}, "
                  f"phase_backend={sensor.phase_backend}, "
                  f"задержка RGB {sensor.delay} строк, сдвиги BGR {sensor.shifts}")
        self.dark2 = None
        self._tiles = {}
        if cfg.get("dark_subtract"):
            dark_file = calibration_input(DARK_FILE)
            if dark_file.is_file():
                dark = np.load(dark_file)
                self.dark2 = np.clip(np.round(dark), 0, 255).astype(np.uint8)
                print(f"  вычитание чёрного включено: B G R "
                      + " ".join(f"{v:.1f}" for v in
                                 dark[:, X0:X1].mean(axis=(0, 1))))
            else:
                print(f"  вычитание чёрного ВКЛЮЧЕНО, но нет {DARK_FILE} - "
                      f"снимите: ./run.sh camera --dark")
        m = cfg.get("ccm")
        if isinstance(m, str) and m == "sdk":
            m9 = (c_float * 9)()
            if self.ksj.KSJ_ColorCorrectionMatrixGet(IDX, m9) < 0:
                print("  цветовая матрица: SDK её не отдал, без неё")
                m = None
            else:
                m = [[m9[r_ * 3 + c_] for c_ in range(3)] for r_ in range(3)]
        rgb = self._set_color(cfg.get("white_balance", DEFAULT_WHITE_BALANCE), m)
        if self.white_balance != DEFAULT_WHITE_BALANCE:
            print("  баланс белого (R G B): "
                  + " ".join(f"{v:g}" for v in self.white_balance))
        if rgb is not None:
            print("  цветовая матрица включена (R G B):\n"
                  + "\n".join("    " + " ".join(f"{v:7.3f}" for v in row)
                               for row in rgb))
        return rgb

    def _load_flat(self):
        """Коэффициенты выравнивания, если оно включено и файл есть."""
        cfg = _flat_settings()
        self._load_color(cfg)
        self.flat2 = None
        self._peak_profile = self._peak_band = self._peak_gain = None
        if not cfg.get("flat_field"):
            print("  выравнивание яркости по ширине выключено "
                  "(camera.flat_field)")
            return
        if cfg["flat_mode"] == "peak":
            path = FLAT_PEAK_FILE
            if not path.is_file():
                print(f"  камера: нет {path}, снимите профиль: ./run.sh camera --flat")
                return
            try:
                with path.open("rb") as f:
                    profile = np.load(f, allow_pickle=False)
                if (not isinstance(profile, np.ndarray)
                        or profile.shape != (SENSOR_ROWS, self.width, self.channels)
                        or profile.dtype.kind not in "fiu"
                        or not np.isfinite(profile).all()
                        or profile.min() < 0 or profile.max() > 255):
                    raise ValueError("некорректные значения или размер")
            except (OSError, ValueError, EOFError) as exc:
                print(f"  камера: не читается {path} ({exc}), снимите профиль заново")
                return
            self._peak_max_gain = float(cfg["flat_max_gain"])
            self._peak_profile = profile.astype(np.float32)
            valve_config.load_valves(only_if_unloaded=True)
            self._refresh_peak_flat(valve_flat_band(self.width))
            return
        if cfg["flat_mode"] != "fixed":
            raise CameraError(f"неизвестный camera.flat_mode: {cfg['flat_mode']!r}")
        flat_file = calibration_input(FLAT_FILE)
        if not flat_file.is_file():
            print(f"  выравнивание яркости ВКЛЮЧЕНО, но нет {FLAT_FILE} - "
                  f"снимите: ./run.sh camera --flat; пока без него")
            return
        gain = np.load(flat_file).astype(np.float32)
        if gain.ndim == 2:                  # старый файл: один на оба ряда
            gain = np.stack([gain, gain])
        if gain.shape[1:] != (self.width, self.channels):
            print(f"  {flat_file}: форма {gain.shape}, а у камеры "
                  f"{(self.width, self.channels)} - снимите заново; пока "
                  f"без выравнивания")
            return
        # Строки порции идут через одну из двух рядов сенсора (чётные -
        # из одного, нечётные - из другого), у каждого ряда свои
        # коэффициенты. Порция всегда чётной высоты, чередование
        # от порции к порции не сбивается.
        self.flat2 = gain
        band = gain[:, X0:X1]
        print(f"  выравнивание яркости включено ({flat_file}"
              f"): поправка в полосе от x{band.min():.2f} до "
              f"x{band.max():.2f}")

    def start(self):
        self.open()
        try:
            if LOG_CAMERA_CENTER_DIP:
                valve_config.load_valves(only_if_unloaded=True)
            self._load_flat()
            self.frames = queue.Queue(maxsize=QUEUE_SIZE)
            frames = queue.Queue(maxsize=QUEUE_SIZE)
            self._calibration_frames = frames
            self.calibration_discarded = 0
            self._detector_ready.clear()
            self._running = True

            t = threading.Thread(target=self._grabber, daemon=True, name="захват")
            t.start()
            self._threads.append(t)

            background = self._collect_background(frames)
            if not self._running:
                raise CameraError(self.capture_error or "захват остановлен при сборе фона")

            if CUT_ASYNC and STREAM_TRACKING:
                for i in range(CUT_WORKERS):
                    t = threading.Thread(target=self._cut_worker, daemon=True,
                                         name=f"вырезание-{i+1}")
                    t.start()
                    self._threads.append(t)

            t = threading.Thread(target=self._detector, args=(background,),
                                 daemon=True, name="детекция")
            t.start()
            self._threads.append(t)
            while not self._detector_ready.wait(timeout=0.1):
                if not self._running or not t.is_alive():
                    raise CameraError(self.capture_error or "детектор не запустился")
            if not self._running:
                raise CameraError(self.capture_error or "захват остановлен при запуске")
        except (Exception, KeyboardInterrupt):
            self.close()
            raise
        print("  камера готова, можно подавать предметы")
        names = {
            "захват",
            "детекция",
            "сортировка",
            "клапаны",
            "сводки",
        }
        
        for t in threading.enumerate():
            if t.name in names or t.name.startswith("вырезание-"):
                print(f"  ПОТОК: {t.name} | TID={t.native_id}")

    def arm(self):
        """Ждём следующий объект: снятое раньше не считается."""
        with self._lock:
            self._wanted_after = self._latest_id
            if self._batch_settings is not None:
                self._new_batch()

    def _new_batch(self):
        first = self.detector.total if self.detector is not None else 0
        self._batch = GrainBatch(self._batch_settings, first)

    def take(self):
        """Кадр с объектом (FRAME_HEIGHT, 2048, 3) в BGR или None."""
        with self._lock:
            if self._batch_settings is not None and self._batch is None:
                self._new_batch()
            if self._latest_id <= self._wanted_after:
                return None
            self._wanted_after = self._latest_id
            self._batch = None
            return self._latest

    def live_graph(self):
        return self._live_graph

    def average_graph(self):
        return self._avg_graph

    def status(self):
        d = self.detector
        gaps = d.gaps if d else 0
        idle = d.idle if d else 0
        # Отсеяно - серий, не прошедших отбор: короткие, мелкие или задевшие
        # край полосы. Соседей убрано - сколько раз предмет, торчавший за
        # край кадра, был заменён пустым фоном вместо того, чтобы резаться.
        extra = ""
        if self.sensor is not None:
            s = self.sensor
            extra += (f", {s.mode}: сетка {s.fixed} строк, выровнено {s.adjusted} пар, "
                      f"по окнам пропущено {s.rejected} пар")
        batch = self._batch
        if batch is not None and not batch.done:
            extra += f", накопление: {batch.progress()}"
        if d and d.rejected:
            extra += f", отсеяно {d.rejected}"
        if d and d.replaced:
            extra += f", соседей убрано с края {d.replaced}"
        if d and d.rebuilds:
            extra += f", фон пересобран {d.rebuilds} раз"
        if self.recoveries:
            extra += f", восстановлений после ошибки {self.recoveries}"
        if self.capture_late:
            extra += f", длинных интервалов захвата {self.capture_late}"
        if self.capture_error:
            extra += f", захват остановлен: {self.capture_error}"
        if self.lag_n:
            extra += (f", порций из буфера драйвера {self.lag_late} из "
                      f"{self.lag_n}, опоздание отметки времени сред "
                      f"{self.lag_sum / self.lag_n:.2f} / макс "
                      f"{self.lag_max:.1f} мс (исправлено)")
        if self.gap_n:
            extra += (f", захват {self.call_sum / self.gap_n:.2f} мс, "
                      f"между захватами сред {self.gap_sum / self.gap_n:.3f}"
                      f" / макс {self.gap_max:.2f} мс")
        # Поток, умерший на исключении, иначе ничем себя не выдаёт: сервер
        # отвечает, а снимка нет. Трассировка его падения - в логе.
        dead = [t.name for t in self._threads if not t.is_alive()]
        if dead and self._running:
            extra += f", ПОТОК УМЕР: {', '.join(dead)} (трассировка в логе)"
        return (f"порций {self.grabbed}, потеряно {self.dropped}, "
                f"разрывов {gaps}, пустых порций {idle}, "
                f"объектов {self.objects}{extra}, "
                f"ошибки {self.errors or 'нет'}")


# --------------------------------------------------------------------------
# Один экземпляр на программу
# --------------------------------------------------------------------------

_camera = None
_start_error = None
_thread = None
_object_sink = None


def set_object_sink(sink, npu_size=None):
    """
    Кому отдавать предметы во время сортировки: sink(предметы, у_края).
    None - не отдавать никому, детектор работает только на съёмку.
    npu_size - (ширина, высота[, ограничение масштаба, считать площадь]) для входа NPU.
    """
    global _object_sink
    _object_sink = None if sink is None else (sink, npu_size)


def _startup():
    """Открытие камеры и сбор фона. Занимает секунды, поэтому в потоке."""
    global _camera, _start_error
    try:
        cam = LineCamera()
        cam.start()
        _camera = cam
    except CameraError as e:
        _start_error = str(e)
        print(f"  камера недоступна: {e}")
    except Exception as e:                   # неожиданность не должна ронять
        _start_error = repr(e)               # сервер вместе с собой
        print(f"  камера не запустилась: {e!r}")


def begin():
    """
    Запускает камеру в фоне и сразу возвращается.

    Запускать нужно при старте программы, а не из обработчика запроса:
    открытие камеры и сбор фона занимают секунды, и если делать это внутри
    обработчика, сервер на всё это время перестаёт отвечать приложению.
    """
    global _thread
    if _thread is not None:
        return
    _thread = threading.Thread(target=_startup, daemon=True)
    _thread.start()


def ready() -> bool:
    """Камера поднялась и снимает."""
    return _camera is not None and _camera._running


def failed() -> bool:
    """Камера не запустилась или остановила захват после сбоя."""
    return (_start_error is not None
            or (_camera is not None and _camera.capture_error is not None))


def arm():
    """Ждём следующий объект. Пока камера не готова - ничего не делает."""
    if _camera is not None:
        _camera.arm()


def take():
    """
    Кадр с объектом или None.

    Здесь же снимается решётка: у двух рядов сенсора разная спектральная
    чувствительность, из-за чего соседние строки отличаются по зелёному
    примерно на 20 уровней. Настройками камеры это не лечится - усиление и
    чёрный уровень действуют на весь кадр и отношение рядов не меняют.
    Медиана ядром 3 убирает 93 процента решётки за 0.7 мс, теряя около
    7 процентов резкости; ядро 5 режет вертикальную детализацию втрое
    сильнее ради лишних полпроцента решётки и потому не берётся.

    Фильтр стоит именно здесь, а не в capture.py: через эту функцию идут
    оба пути - и сервер, и прямой запуск line_camera.py, - поэтому кадр,
    сохранённый локально, совпадает с тем, что получает приложение.
    Поток, по которому работает детектор, фильтр не трогает: там решётку
    и так снимает построчное вычитание медианы в _mask.
    """
    if _camera is None:
        return None
    frame = _camera.take()
    if frame is None:
        return None
    if FLIP_OUTPUT:
        frame = np.ascontiguousarray(frame[::-1])
    if MEDIAN_KERNEL <= 1:
        return frame
    return cv2.medianBlur(frame, MEDIAN_KERNEL)


def live_graph():
    """Текущая строка для графика: R,G,B подряд по пикселям. None, если нет."""
    return None if _camera is None else _camera.live_graph()


def average_graph():
    """Усреднённая строка для графика. None, если камеры нет."""
    return None if _camera is None else _camera.average_graph()


def reset_sorting_profile():
    """Reset profiling maxima at session start (without changing detection)."""
    cam = _camera
    if cam is None:
        return
    cam.reset_pipeline_metrics()
    if not PIPELINE_TIMING:
        return
    cam.snapshot_max_ns = 0
    cam.cut_wait_max_ms = 0.0
    cam.cut_pending_max = 0
    with cam._cut_stats_lock:
        cam.cut_busy_max = cam.cut_busy
        cam.cut_reorder_pending_max = len(cam._cut_ready)
        cam.cut_order_wait_max_ms = 0.0
        for values in cam.cut_profile_samples.values():
            values.clear()
    det = cam.detector
    if det is not None and hasattr(det, 'stream_mask_max_ns'):
        det.stream_mask_max_ns = 0
        det.stream_track_max_ns = 0
        det.stream_onrun_max_ns = 0


def sorting_metrics():
    """Снимок счётчиков для лога; не меняет состояние камеры/детектора."""
    cam = _camera
    if cam is None:
        return None
    d = cam.detector
    # Copy bounded samples under their writer lock. NumPy percentile must
    # never iterate a deque while a cut worker appends to it.
    with cam._cut_stats_lock:
        cut_samples = {key: tuple(values) for key, values in cam.cut_profile_samples.items()}
    result = dict(grabbed=cam.grabbed, dropped=cam.dropped,
                  gaps=d.gaps if d else 0, recoveries=cam.recoveries,
                  capture_late=cam.capture_late, capture_error=cam.capture_error,
                  capture_rate=cam.capture_rate, exposure_ms=cam.exposure_ms,
                  sort_errors=cam.sort_errors,
                  chunk_rows=cam.chunk_rows, width=cam.width,
                  queue=cam.frames.qsize(),
                  cut_async=bool(CUT_ASYNC and STREAM_TRACKING),
                  cut_workers=CUT_WORKERS if CUT_ASYNC and STREAM_TRACKING else 0,
                  cut_enqueued=cam.cut_enqueued,
                  cut_completed=cam.cut_completed,
                  cut_queue_full=cam.cut_queue_full,
                  cut_queue=cam.cut_queue.qsize(),
                  cut_pending_max=cam.cut_pending_max,
                  cut_wait_sum_ms=cam.cut_wait_sum_ms,
                  cut_wait_max_ms=cam.cut_wait_max_ms,
                  cut_wait_n=cam.cut_wait_n,
                  cut_busy=cam.cut_busy,
                  cut_busy_max=cam.cut_busy_max,
                  cut_reorder_pending=len(cam._cut_ready),
                  cut_reorder_pending_max=cam.cut_reorder_pending_max,
                  cut_order_wait_n=cam.cut_order_wait_n,
                  cut_order_wait_sum_ms=cam.cut_order_wait_sum_ms,
                  cut_order_wait_max_ms=cam.cut_order_wait_max_ms,
                  cut_profile_quantiles={key: ((float(np.percentile(values,95)),
                                                float(np.percentile(values,99)))
                                               if values else (0.0, 0.0))
                                         for key, values in cut_samples.items()
                                         if values or not key.endswith('CPP')},
                  snapshot_n=cam.snapshot_n,
                  snapshot_sum_ns=cam.snapshot_sum_ns,
                  snapshot_max_ns=cam.snapshot_max_ns,
                  pipeline_timing=PIPELINE_TIMING)
    result.update(cam.pipeline_metrics)
    if PIPELINE_TIMING:
        result['pipeline_pending_max'] = cam.pipeline_pending_max
    if d is not None and hasattr(d, "stream_pieces"):
        result.update(stream_finished=d.stream_finished,
                      stream_emitted=d.stream_emitted,
                      stream_empty=d.stream_empty,
                      stream_invalid=d.stream_invalid,
                      stream_assembly_limit_rows=d.stream_assembly_limit_rows,
                      stream_assembly_skipped=d.stream_assembly_skipped,
                      stream_resets=d.stream_resets,
                      stream_merged=d._tracker.merged,
                      stream_active=len(d._tracker.active),
                      stream_pieces=d.stream_pieces,
                      stream_mask_ns=d.stream_mask_ns,
                      stream_track_ns=d.stream_track_ns,
                      stream_mask_max_ns=d.stream_mask_max_ns,
                      stream_track_max_ns=d.stream_track_max_ns,
                      stream_onrun_n=d.stream_onrun_n,
                      stream_onrun_sum_ns=d.stream_onrun_sum_ns,
                      stream_onrun_max_ns=d.stream_onrun_max_ns,
                      stream_prefilter_area=d.stream_prefilter_area,
                      stream_prefilter_edge=d.stream_prefilter_edge,
                      stream_tracker_indexed_rows=d._tracker.indexed_rows,
                      stream_tracker_linear_rows=d._tracker.linear_rows,
                      stream_tracker_index_candidates=d._tracker.index_candidates,
                      stream_tracker_linear_candidates=d._tracker.linear_candidates)
    return result


def status():
    if _camera is None:
        if _start_error:
            return _start_error
        return "запускается" if _thread is not None else "не запущена"
    return _camera.status()


def stop():
    global _camera
    if _camera is not None:
        _camera.close()
        _camera = None


# False - камера только снимает, без детекции: так её запускают калибровки
# в camera_tools.py.
_detect_enabled = True


def main():
    """Проверки и калибровки теперь в camera_tools.py; старые ключи работают."""
    from tools import camera_tools
    camera_tools.main()


if __name__ == "__main__":
    main()
