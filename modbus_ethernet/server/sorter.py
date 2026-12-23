"""
Сортировка: найти предмет, распознать его сетью и отбить клапаном.

Как это идёт по шагам:

    1. Приложение по кнопке "Старт" пишет настройки и регистр 1 = 2.
       Перед этим идут блоки в 120999..., 390000, 9402000..., 9700000 -
       по ним сортировка отличается от съёмки (у съёмки перед стартом
       отдельные записи в 5, 13, 14, 15, а после - метка 65278 в 401999).
    2. Детектор камеры (line_camera.py) находит серию строк с предметами.
       Каждый предмет в ней вырезается отдельно: рамка по ширине и маска
       на чёрном фоне - так же, как готовились картинки для обучения.
    3. Сеть на NPU (модель и классы из models.yaml) называет класс.
    4. Если класс в списке отбиваемых (config.json, sorting.reject_classes),
       выбираются клапаны: зона клапана тянется от середины до соседа слева
       до середины до соседа справа, координаты присылает приложение.
       Предмет отбивают все клапаны, в зону которых он попал.
    5. Срок SPI отсчитывается от переднего края или от центра маски
       (sorting.valve_timing). В режиме centroid к задержке из регистра 11
       прибавляется sorting.processing_budget_ms.
       Задержка - в тактах по 250 мкс (настройка delay_tick_ms): 10 в
       приложении - это 2,5 мс, 40 - 10 мс. Импульс задаёт регистр 10.

Регистр 1 с любым значением, кроме 2, останавливает сортировку; метка
съёмки в 401999 - тоже.

Классификация и открытие клапанов идут в своих потоках: детекция камеры
их не ждёт, а клапаны открываются по часам, а не когда сеть освободится.

Настройки - секция "sorting" в config.json (или config.yaml) рядом со
скриптом. Достаточно указать то, что отличается от SORT_DEFAULTS ниже:

    "sorting": {
        "reject_classes": ["bad"]
    }
"""

import heapq
import itertools
import math
import os
from pathlib import Path
import queue
import threading
import time

import cv2
import numpy as np

from . import valves
from .gc_monitor import SessionGC, rss_mib
from . import diagnostic_capture as diag
from .grain_input import class0_rule, choose_class, CropQuality, foreground_area
from .model_paths import find_config, model_file
from .model_input import detail_mode, enhance_rgb, train_area
from .model_input import encode_model_color, model_color_space, ResizeSpec, resize_pad
from .paths import RUNS_DIR, SERVER_DIR, STATE_DIR, existing_file
from .valve_config import (CONFIG, HERE, REGISTERS, VALVE_BASE,
                          VALVE_COUNT_REG)

# --------------------------------------------------------------------------
# Регистры
# --------------------------------------------------------------------------

COMMAND_REG = 1             # 2 - старт, остальное - стоп
COMMAND_START = 2
DELAY_REG = 11              # через сколько после камеры открывать, такты
DURATION_REG = 10           # сколько держать клапан открытым, мс
SHOOT_TAG_REG = 401999      # метка съёмки
SHOOT_TAG = 65278

# Чем начало сортировки отличается от начала съёмки - по логам 14:01 и
# 14:09. Признак сортировки - блоки, которые приложение пишет только перед
# ней. Признак съёмки - ОТДЕЛЬНЫЕ записи в 5, 13, 14, 15: внутри общего
# блока "регистр 2, количество 58" эти регистры есть в обоих режимах.
SORT_MARK_STARTS = {120999, 390000, 9700000}
SORT_MARK_RANGES = ((121000, 125096), (9402000, 9406096))
SHOOT_MARK_STARTS = {5, 13, 14, 15}

# --------------------------------------------------------------------------
# Настройки
# --------------------------------------------------------------------------

SORT_DEFAULTS = {
    # Имена классов, которые надо отбивать - как папки при обучении
    # (они же записаны в models.yaml, поле classes).
    "reject_classes": [],
    # Где лежит models.yaml. Путь к модели внутри него считается от
    # папки, где лежит сам models.yaml.
    "model_config": "../models.yaml",
    # Отбивать, только если сеть уверена хотя бы настолько. 0 - всегда.
    "min_confidence": 0.0,
    "class0_threshold": None,
    # Ядро NPU: 0, 1, 2, или -1 - пусть выбирает сам.
    "npu_core": 0,
    # "python" = RKNNLite, "cpp" = постоянный контекст через libjelly_rknn.so.
    "npu_backend": "python",
    # Подготовка BGR вырезки к размеру модели и преобразование в RGB.
    "npu_prepare_backend": "python",
    # Столько полных классификаций выполнить на каждом ядре до сортировки.
    "npu_warmup_calls": 200,
    # Необязательно: путь к настоящей вырезке для прогрева (от каталога сервера).
    # Если не задан, используется искусственная вырезка похожей формы.
    "npu_warmup_crop": "",
    # Длина такта задержки (регистр 11), мс. Приложение задаёт задержку
    # не в миллисекундах, а в тактах по 250 мкс: 10 - это 2,5 мс.
    "delay_tick_ms": 0.25,
    # То же для длительности (регистр 10). Она приходит в миллисекундах.
    "duration_tick_ms": 1.0,
    # Сколько миллисекунд в одной единице длительности кадра платы (в
    # кадр уходит 0..31 единиц). 1.0 - число из регистра 10 уходит в
    # кадр как есть.
    "ms_per_duration_unit": 1.0,
    # В режиме centroid срок SPI = время съёмки центра + бюджет + регистр 11.
    # Бюджет отсчитывается от первой строки для статистики готовности решения.
    "valve_timing": "front",
    "processing_budget_ms": 10.0,
    "centroid_late_ms": 1.0,
    # Решение может опоздать: предмет уже пролетел мимо клапанов. Если
    # опоздание меньше этого, клапан открывается сразу; если больше -
    # не открывается совсем, а в сводке растёт счётчик опозданий.
    "late_limit_ms": 20,
    # Команды, которые должны уйти почти одновременно, сливаются в один
    # кадр: так плата получает их вместе, а не одну поверх другой.
    "merge_ms": 2,
    # Как часто печатать сводку, секунд.
    "summary_sec": 10,
    # Печатать ли каждый отбитый предмет. Сводка печатается в любом случае.
    "log_each": True,
    # Сохранять вырезки в папку - проверить, что сеть видит то же, что
    # при обучении. Пустая строка - не сохранять. Не больше save_limit
    # картинок за одну сортировку.
    "save_dir": "",
    "save_limit": 500,
    # Где клапаны на снимке ЭТОЙ камеры, столбцы сенсора 0..2047. Пусто -
    # брать координаты из приложения. Приложение настроено под старую
    # камеру, и у новой масштаб, сдвиг, а то и направление могут быть
    # другими - тогда клапаны срабатывают, но соседние. Варианты:
    #   [x1, xN]        - центр первого и последнего клапана, остальные
    #                     поровну между ними; x1 > xN, если камера видит
    #                     ленту зеркально;
    #   [x1, x2, ... xN] - центр каждого клапана, по номерам.
    "valve_x": [],
    # Инверсия позиции предмета: камера видит ленту зеркально - предмет,
    # пролетающий у правого края, на снимке слева. true - позиция
    # отражается перед выбором клапана, и предмет под клапаном 1 уходит
    # клапану 32, под клапаном 2 - клапану 31 и так далее.
    "mirror_x": False,
    # Ось отражения, столбец сенсора. null - середина между первым и
    # последним клапаном: тогда номера клапанов просто идут в обратном
    # порядке. 1023.5 - середина сенсора.
    "mirror_center": None,
}

CFG = dict(SORT_DEFAULTS)
CFG.update(CONFIG.get("sorting") or {})
QUALITY = CropQuality.parse(CFG.get("crop_quality", {}))
if CFG["valve_timing"] not in ("front", "centroid"):
    raise ValueError("sorting.valve_timing: задайте front или centroid")
CENTER_VALVE_TIMING = CFG["valve_timing"] == "centroid"
PROCESSING_BUDGET_MS = float(CFG["processing_budget_ms"])
CENTROID_LATE_MS = float(CFG["centroid_late_ms"])
if not math.isfinite(PROCESSING_BUDGET_MS) or PROCESSING_BUDGET_MS < 0:
    raise ValueError("sorting.processing_budget_ms: задайте конечное число >= 0")
if not math.isfinite(CENTROID_LATE_MS) or CENTROID_LATE_MS <= 0:
    raise ValueError("sorting.centroid_late_ms: задайте конечное число > 0")
NPU_CORES = CFG.get("npu_cores", [int(CFG["npu_core"])])
if (not isinstance(NPU_CORES, list) or not NPU_CORES
        or any(type(core) is not int or core not in (-1, 0, 1, 2) for core in NPU_CORES)
        or len(set(NPU_CORES)) != len(NPU_CORES)
        or (-1 in NPU_CORES and len(NPU_CORES) > 1)):
    raise ValueError("sorting.npu_cores: задайте разные ядра 0..2 или [-1]")
_ready_cores = set()
_init_done_cores = set()
LOG_CFG = dict(CONFIG.get("logging") or {})
LOG_OBJECTS = bool(LOG_CFG.get("log_objects", CFG["log_each"]))
LOG_SUMMARY = bool(LOG_CFG.get("log_summary", True))
SUMMARY_SEC = max(0.1, float(LOG_CFG.get("summary_sec", CFG["summary_sec"])))
LOG_POSITIONS = bool(LOG_CFG.get("log_positions", False))
NPU_WARN_MS = float(LOG_CFG.get("npu_warn_ms", 5.0))
ASSEMBLY_WARN_MS = max(0.0, float(LOG_CFG.get("assembly_warn_ms", 6.0)))
NPU_DETAIL_EACH = bool(LOG_CFG.get("npu_detail_each", False))
PIPELINE_TIMING = bool(LOG_CFG.get("pipeline_timing", True))
PIPELINE_TIMING_EACH = bool(LOG_CFG.get("pipeline_timing_each", True))
# Имена классов - строки (это имена папок при обучении). Если в настройках
# записано число, например 0 вместо "0", приводим к строке, иначе класс
# не совпал бы ни с одним ответом сети и молча не отбивался бы.
CFG["reject_classes"] = [str(c) for c in (CFG["reject_classes"] or [])]


# --------------------------------------------------------------------------
# Сеть
# --------------------------------------------------------------------------

class Classifier:
    """Модель .rknn на NPU. Создавать и вызывать из одного потока."""

    def __init__(self, core=None):
        try:
            import yaml
        except ImportError:
            raise RuntimeError("нет модуля PyYAML для чтения models.yaml: "
                               "python3 -m pip install pyyaml")
        path = find_config(CFG["model_config"], HERE)
        self.config_path = path
        with open(path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        # YAML: [N, C, H, W]. Раньше предполагался квадратный вход.
        self.resize_spec = ResizeSpec.from_config(cfg)
        self.detail_mode = detail_mode(cfg.get('detail_mode', 'off'))
        self.train_min_area = train_area(cfg.get('train_min_area', 0))
        self.color_space = model_color_space(cfg.get("color_space", "rgb"))
        shape = cfg["input_size"]
        if len(shape) != 4 or int(shape[1]) != 3:
            raise ValueError(f"неожиданный вход NCHW: {shape}")
        self.height = int(shape[2])
        self.width = int(shape[3])
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"некорректный вход NCHW: {shape}")
        self.size = self.width  # обратная совместимость с внешними вызовами
        self.classes = [str(c) for c in cfg["classes"]]
        self.class_rule = class0_rule(self.classes, CFG["class0_threshold"])
        model = str(model_file(path, cfg["rknn"]))
        if not os.path.exists(model):
            raise RuntimeError(f"нет модели {model}")

        self.backend = str(CFG["npu_backend"]).lower()
        core_id = int(CFG["npu_core"]) if core is None else int(core)
        if self.backend == "python":
            try:
                from rknnlite.api import RKNNLite
            except ImportError:
                raise RuntimeError("нет rknn-toolkit-lite2 (модуль rknnlite) "
                                   "в этом Python")
            cores = {0: RKNNLite.NPU_CORE_0, 1: RKNNLite.NPU_CORE_1,
                     2: RKNNLite.NPU_CORE_2, -1: RKNNLite.NPU_CORE_AUTO}
            self.rknn = RKNNLite()
            if self.rknn.load_rknn(model) != 0:
                raise RuntimeError(f"load_rknn не открыл {model}")
            if self.rknn.init_runtime(core_mask=cores[core_id]) != 0:
                raise RuntimeError("init_runtime не запустил NPU")
        elif self.backend == "cpp":
            from .backends.cpp_rknn_backend import CppRKNN
            self.rknn = CppRKNN(model, core_id)
            if self.rknn.input_bytes != self.height * self.width * 3:
                raise RuntimeError("размер входа C++ RKNN не совпадает с models.yaml")
            if self.rknn.output_count != len(self.classes):
                raise RuntimeError("размер выхода C++ RKNN не совпадает с classes")
        else:
            raise ValueError("sorting.npu_backend: используйте 'python' или 'cpp'")
        self.prepare_backend = str((CFG.get('npu_prepare_backend') or 'python')).lower()
        if self.prepare_backend == 'cpp':
            from .backends.cpp_prepare_backend import CppPrepare
            self.cpp_prepare = CppPrepare()
        elif self.prepare_backend != 'python':
            raise ValueError("sorting.npu_prepare_backend: задайте python или cpp")
        self.model = model

        # Первый вывод после загрузки в разы медленнее остальных: NPU
        # прогревается. Делаем это сразу, иначе опоздает первый предмет.
        black = np.zeros((self.height, self.width, 3), np.uint8)
        dummy = encode_model_color(black, self.color_space)[None]
        for _ in range(10):
            self.rknn.inference(inputs=[dummy])
        t = time.monotonic()
        for _ in range(20):
            self.rknn.inference(inputs=[dummy])
        self.infer_ms = (time.monotonic() - t) / 20 * 1000

    def warmup(self, core):
        """Прогнать обычный путь классификации до приёма объектов."""
        calls = int(CFG["npu_warmup_calls"])
        if calls < 0:
            raise ValueError("sorting.npu_warmup_calls должно быть >= 0")
        if not calls:
            return

        crop_path = CFG["npu_warmup_crop"]
        if crop_path:
            path = Path(crop_path)
            crop_path = SERVER_DIR / path
            if not path.is_absolute() and path.parts[:1] == ("warmup",):
                crop_path = existing_file(STATE_DIR / path, crop_path)
            crop = cv2.imread(str(crop_path), cv2.IMREAD_COLOR)
            if crop is None:
                raise RuntimeError(f"не удалось прочитать вырезку прогрева: {crop_path}")
        else:
            # Форма и яркость близки к реальному зерну на чёрном фоне.
            crop = np.zeros((16, 48, 3), dtype=np.uint8)
            cv2.ellipse(crop, (24, 8), (17, 5), 0, 0, 360,
                        (70, 170, 230), -1)

        start = time.perf_counter_ns()
        max_rknn_ms = 0.0
        max_call = 0
        slow = 0
        for i in range(1, calls + 1):
            _, _, timings = self.classify_timed(crop)
            elapsed = timings['Подг'] + timings['RKNN'] + timings['Рез']
            if elapsed > 3.0:
                slow += 1
            if timings['RKNN'] > max_rknn_ms:
                max_rknn_ms = timings['RKNN']
                max_call = i
        total_ms = (time.perf_counter_ns() - start) / 1e6
        print(f"NPU WARMUP core={core} calls={calls} total_ms={total_ms:.1f} "
              f"slow_over_3ms={slow} max_rknn_ms={max_rknn_ms:.2f} "
              f"max_call={max_call} source={crop_path or 'synthetic'} "
              f"crop={crop.shape[1]}x{crop.shape[0]}")

    def classify_timed(self, crop_bgr=None, *, npu_input=None):
        """(class, confidence, timings): preparation / RKNN / result, ms.

        `thread_cpu_ms` measures CPU consumption by this Python thread,
        while `rknn_ms` measures elapsed wall time, including waits in the
        driver. Their difference is only a diagnostic clue, not proof of
        which device or lock caused a long call.
        """
        start = time.perf_counter_ns()
        if npu_input is not None:
            if (npu_input.shape != (1, self.height, self.width, 3)
                    or npu_input.dtype != np.uint8 or not npu_input.flags.c_contiguous):
                raise ValueError("неверный RGB-тензор из C++ вырезания")
            inp = npu_input
        elif self.prepare_backend == 'cpp':
            inp = self.cpp_prepare(crop_bgr, self.width, self.height, self.resize_spec.cap)
        else:
            padded = resize_pad(crop_bgr, self.width, self.height, spec=self.resize_spec)
            rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
            inp = np.expand_dims(rgb, 0)
        if self.detail_mode != 'off' or self.color_space == 'lab':
            rgb = enhance_rgb(inp[0], self.detail_mode)
            inp = encode_model_color(rgb, self.color_space)[None]
        before_rknn = time.perf_counter_ns()
        cpu_before = time.thread_time_ns()
        out = self.rknn.inference(inputs=[inp])
        cpu_after = time.thread_time_ns()
        after_rknn = time.perf_counter_ns()
        logits = np.asarray(out[0], dtype=np.float64).ravel()
        idx, confidence = choose_class(logits, self.class_rule)
        end = time.perf_counter_ns()
        prepare_ms = (before_rknn - start) / 1e6
        if npu_input is not None and self.color_space == 'rgb' and self.detail_mode == 'off':
            prepare_ms = 0.0  # RGB preparation was timed in the cut worker.
        return (self.classes[idx], confidence, {
            'Подг': prepare_ms,
            'RKNN': (after_rknn-before_rknn) / 1e6,
            'Рез': (end-after_rknn) / 1e6,
            'RKNN_CPU': (cpu_after-cpu_before) / 1e6,
        })

    def __call__(self, crop_bgr):
        """Compatibility with existing callers."""
        name, conf, _ = self.classify_timed(crop_bgr)
        return name, conf


# --------------------------------------------------------------------------
# Клапаны по координатам
# --------------------------------------------------------------------------

def valve_zones():
    """
    Зоны клапанов по координатам из приложения: [(левая, правая, индекс)].

    Граница между соседями - посередине. У крайних клапанов зона уходит
    наружу на столько же, на сколько к соседу. Индекс - номер клапана в
    приложении минус один.
    """
    pts = sorted(_valve_points()[0])
    zones = []
    for k, (c, i) in enumerate(pts):
        if len(pts) == 1:
            left, right = float("-inf"), float("inf")
        else:
            left = ((pts[k - 1][0] + c) / 2 if k
                    else c - (pts[1][0] - c) / 2)
            right = ((c + pts[k + 1][0]) / 2 if k + 1 < len(pts)
                     else c + (c - pts[k - 1][0]) / 2)
        zones.append((left, right, i))
    return zones


def _valve_points():
    """
    Центры клапанов: ([(x, индекс)], откуда взяты).
    Из настройки valve_x, если она задана, иначе из приложения.
    """
    vx = [float(v) for v in (CFG.get("valve_x") or [])]
    n = valves.VALVE_COUNT
    if len(vx) == 2 and n > 1:
        a, b = vx
        return ([(a + (b - a) * i / (n - 1), i) for i in range(n)],
                f"config.json, valve_x {a:g}..{b:g}")
    if len(vx) > 2:
        return [(x, i) for i, x in enumerate(vx)], "config.json, valve_x"
    count = int(REGISTERS.get(VALVE_COUNT_REG, 0) or 0)
    pts = [(int(REGISTERS.get(VALVE_BASE + i, 0) or 0), i)
           for i in range(count)]
    return [p for p in pts if p[0] > 0], "приложение"


def _mirror_axis():
    """Столбец, вокруг которого отражается позиция, или None - без инверсии."""
    if not CFG.get("mirror_x"):
        return None
    if CFG.get("mirror_center") is not None:
        return float(CFG["mirror_center"])
    xs = [x for x, _ in _valve_points()[0]]
    return (min(xs) + max(xs)) / 2 if xs else 1023.5


def object_position(obj):
    """
    Где предмет для выбора клапана: (x0, x1, описание для лога).

    x0, x1 - столбцы снимка; при инверсии - отражённые. Описание говорит,
    где предмет на снимке, который видит приложение: столбцы, центр и
    доля ширины слева направо, и куда он ушёл после инверсии.
    """
    from . import capture
    x0, x1 = obj["x0"], obj["x1"]
    c = (x0 + x1) / 2
    width = getattr(capture, "WIDTH", 2048) or 2048
    text = (f"на снимке x {x0}..{x1}, {c / width * 100:.0f}% ширины "
            f"слева")
    axis = _mirror_axis()
    if axis is not None:
        x0, x1 = 2 * axis - x1, 2 * axis - x0
        text += f", с инверсией x {x0:.0f}..{x1:.0f}"
    return x0, x1, text


def _span(hit):
    """Клапаны для лога: '3-5', '7' или '-'."""
    n = _numbers(hit)
    if not n:
        return "-"
    return str(n[0]) if len(n) == 1 else f"{n[0]}-{n[-1]}"


def _numbers(hit):
    """Номера клапанов для лога - как в приложении и в проверке механики."""
    return [v * valves.VALVE_DIVISOR + valves.VALVE_NUMBER_BASE for v in hit]


def board_valve(index):
    """
    Индекс клапана в приложении -> номер клапана на плате, или None.
    Пересчёт тот же, что при проверке механики (valves.on_write), чтобы
    клапан N в приложении был одним и тем же в обоих режимах.
    """
    v = (index + 1 - valves.VALVE_NUMBER_BASE) // valves.VALVE_DIVISOR
    return v if 0 <= v < valves.VALVE_COUNT else None


def valves_for(x0, x1, zones):
    """Клапаны платы, в зону которых попал предмет [x0, x1)."""
    out = set()
    for left, right, i in zones:
        if x0 < right and x1 > left:
            v = board_valve(i)
            if v is not None:
                out.add(v)
    return sorted(out)


# --------------------------------------------------------------------------
# Состояние
# --------------------------------------------------------------------------

_lock = threading.RLock()  # события и согласованные счётчики сессии
_init_cv = threading.Condition(_lock)
_gc_monitor = SessionGC(CONFIG.get("gc", {}))
_active = False
_session = 0                 # номер сортировки: старые события не трогать
_next_mode = None            # "sorting" / "shooting" - что подготовлено
_duration_ms = 0
_delay_ms = 0
_units = 1                   # длительность в единицах платы
_saved = 0
_started_at = None
_camera_base = None
_pipeline_previous = None
_logger_base = 0
_spi_inflight = 0

_objects = queue.Queue(maxsize=256)
_events = []                 # куча (срок, ID события, клапаны, единиц, сессия, номер объекта)
_events_cv = threading.Condition(_lock)
_seq = itertools.count()
_threads = []

_classifier = None
_classifier_error = None


class _Stats:
    def __init__(self):
        self.reset()

    def reset(self):
        self.seen = 0
        self.queued = 0        # объектов принято в очередь NPU
        self.npu_pending = 0  # individual crops, including current queue bundle
        self.npu_peak = 0
        self.npu_bundle_peak = 0
        self.npu_prepared_in_cut = 0
        self.post_small = 0
        self.post_skipped = 0
        self.post_small_class = {}
        self.post_small_queued = 0
        self.by_class = {}
        self.rejected = 0       # поставлены в очередь клапанов (не факт отбивания)
        self.low_conf = 0
        self.no_valve = 0
        self.fired = 0          # успешные вызовы SPI, кадры могут объединяться
        self.spi_errors = 0
        self.late = 0           # решения, поставленные в очередь позже срока
        self.too_late = 0       # команда отменена по пределу опоздания
        self.budget_measured = 0
        self.budget_over = 0
        self.no_center_time = 0
        self.spi_expired = 0
        self.at_edge = 0
        self.dropped = 0
        self.unknown = 0
        self.errors = 0
        self.no_time = 0
        self.latency = []
        self.parts = {k: [] for k in ("Сбор", "Дет", "КамОч", "КамОчЗак", "Возраст", "ВозрастЗак", "Сним", "СнимCPU", "ВырОч", "Выр", "ВырПор", "Оч", "NPU", "Подг", "RKNN", "Рез", "Проч")}
        self.spi_late = []      # отклонение начала вызова SPI от due, со знаком

    def short(self):
        cls = " ".join(f"Кл{k}={v}" for k, v in sorted(self.by_class.items()))
        text = (f"объектов={self.seen} | {cls or 'нет классов'} | "
                f"OK={self.rejected - self.late} Поздно={self.late} "
                f"Не отправлено={self.too_late} Проход={self.passed()} "
                f"| SPI кадров={self.fired} ошибок={self.spi_errors}")
        bad = [f"{name}={value}" for name, value in (
            ("край", self.at_edge), ("потеряно", self.dropped),
            ("вне клапанов", self.no_valve), ("неуверенно", self.low_conf),
            ("без модели", self.unknown), ("ошибки", self.errors)) if value]
        if bad:
            text += " | " + " ".join(bad)
        if CENTER_VALVE_TIMING:
            text += f" | {self.center_timing_text()}"
        text += f" | NPUоч пик={self.npu_peak} тек={self.npu_pending}"
        if self.latency:
            text += (f" | Итог сред={np.mean(self.latency):.2f} "
                     f"p95={np.percentile(self.latency, 95):.2f} "
                     f"макс={max(self.latency):.2f} мс")
        return text

    def passed(self):
        return sum(v for k, v in self.by_class.items()
                   if k not in CFG["reject_classes"])

    def center_timing_text(self):
        return (f"Отброс: обсчёт >{PROCESSING_BUDGET_MS:g} мс="
                f"{self.budget_over}/{self.budget_measured} | "
                f"без времени центра={self.no_center_time} | "
                f"просрочено перед SPI={self.spi_expired}")

    def line(self):
        n = self.rejected + self.too_late + self.low_conf + self.no_valve + self.no_center_time
        on = self.rejected - self.late
        pct = lambda v: f" ({100*v/n:.1f}%)" if n else ""
        cls = " | ".join(f"Класс {k}: {v}" for k, v in sorted(self.by_class.items()))
        lines = [f"  Объектов классифицировано: {sum(self.by_class.values())} | {cls or 'нет классов'}",
                 f"  Принято в очередь: {self.queued} | разобрано: {self.seen} | "
                 f"не разобрано на стоп: {max(0, self.queued - self.seen - self.errors)}",
                 f"  Вовремя: {on}{pct(on)} | С опозданием: {self.late}{pct(self.late)} | "
                 f"Не отправлено по сроку: {self.too_late}{pct(self.too_late)} | Проход: {self.passed()}",
                 f"  Отказы: низкая уверенность={self.low_conf} вне клапанов={self.no_valve} "
                 f"край={self.at_edge} очередь полна={self.dropped} без модели={self.unknown} "
                 f"ошибки={self.errors} без метки времени={self.no_time}",
                 f"  ОЧЕРЕДЬ NPU: пик объектов={self.npu_peak} "
                 f"пик пакетов={self.npu_bundle_peak} осталось={self.npu_pending}",
                 "  ВРЕМЯ, мс       СРЕДНЕЕ      P95      P99      МАКС"]
        for name, values in [*self.parts.items(), ("ИТОГ", self.latency),
                             ("SPI откл.", self.spi_late)]:
            if values:
                lines.append(f"  {name:<14} {np.mean(values):8.2f} "
                             f"{np.percentile(values, 95):8.2f} "
                             f"{np.percentile(values, 99):8.2f} {max(values):8.2f}")
            else:
                lines.append(f"  {name:<14} {'—':>8} {'—':>8} {'—':>8} {'—':>8}")
        lines.append(f"  SPI: успешных кадров={self.fired} | ошибок={self.spi_errors}")
        if QUALITY.mode != 'off':
            lines.append(f"  После маски: площадь < {QUALITY.min_area} пикс. у {self.post_small} | "
                         f"пропущено без NPU={self.post_skipped} "
                         f"малые по классам={self.post_small_class} "
                         f"малые в очереди клапанов={self.post_small_queued}")
        if self.npu_prepared_in_cut:
            lines.append(f"  Вход NPU из вырезания={self.npu_prepared_in_cut}/{self.seen}")
        if CENTER_VALVE_TIMING:
            lines.append(f"  {self.center_timing_text()}")
        return "\n".join(lines)


_stats = _Stats()
_total = _Stats()
_summary_at = time.monotonic()


def _count(name, n=1):
    with _lock:
        setattr(_stats, name, getattr(_stats, name) + n)
        setattr(_total, name, getattr(_total, name) + n)


def _camera_summary(before, after):
    if after is None:
        return "  Камера: нет данных"
    prefix = ""
    if before is None:
        before = {}
        prefix = "  Камера не была готова на старте; ниже счётчики с её запуска.\n"
    def delta(key):
        return after.get(key, 0) - before.get(key, 0)
    text = (f"  Камера: порций={delta('grabbed')} потери={delta('dropped')} "
            f"разрывы={delta('gaps')} восстановлений={delta('recoveries')} "
            f"интервалы >1,5 периода={delta('capture_late')} "
            f"ошибки вырезки={delta('sort_errors')} очередь={after['queue']}")
    if after.get('capture_error'):
        text += f" | сбой захвата: {after['capture_error']}"
    text += "\n" + _capture_summary(before, after)
    if after.get('cut_async'):
        ncut = delta('cut_wait_n')
        wms = delta('cut_wait_sum_ms')
        text += (f"\n  ВЫРЕЗАНИЕ: workers={after.get('cut_workers', 1)} "
                 f"принято={delta('cut_enqueued')} "
                 f"готово={delta('cut_completed')} "
                 f"резервных={delta('cut_queue_full')} "
                 f"в очереди={after.get('cut_queue', 0)} "
                 f"макс очередь={after.get('cut_pending_max', 0)} "
                 f"ожидание сред={wms/ncut if ncut else 0:.2f} мс "
                 f"макс={after.get('cut_wait_max_ms', 0):.2f} мс "
                 f"занято={after.get('cut_busy', 0)}/пик={after.get('cut_busy_max', 0)} "
                 f"переупорядочено ожидание={after.get('cut_reorder_pending', 0)}"
                 f"/пик={after.get('cut_reorder_pending_max', 0)} "
                 f"ожидание порядка макс={after.get('cut_order_wait_max_ms', 0):.2f} мс")
        profile = after.get('cut_profile_quantiles') or {}
        if profile:
            text += ("\n  ВЫРЕЗАНИЕ P95/P99 мс (*последние до 4096 заданий): " +
                     " ".join(f"{name}={pair[0]:.2f}/{pair[1]:.2f}"
                              for name, pair in profile.items()))
    if "stream_pieces" in after:
        n = delta('stream_pieces')
        text += (f"\n  STREAM: завершено={delta('stream_finished')} "
                 f"выдано={delta('stream_emitted')} пустых={delta('stream_empty')} "
                 f"невалидных={delta('stream_invalid')} "
                 f"до снимка (площадь/край)={delta('stream_prefilter_area')}/"
                 f"{delta('stream_prefilter_edge')} объединено={delta('stream_merged')} "
                 f"сброшено={delta('stream_resets')} активно на стоп={after['stream_active']}")
        if after.get('stream_assembly_limit_rows') is not None:
            text += (f" | длиннее лимита сбора={delta('stream_assembly_skipped')} "
                     f"(лимит {after['stream_assembly_limit_rows']} строк)")
        if n > 0:
            text += (f" | индекс строк={delta('stream_tracker_indexed_rows')} "
                     f"линейных={delta('stream_tracker_linear_rows')} "
                     f"кандидатов(инд/лин)={delta('stream_tracker_index_candidates')}/"
                     f"{delta('stream_tracker_linear_candidates')}")
            text += (f" | маска={delta('stream_mask_ns')/n/1e6:.3f} "
                     f"трек={delta('stream_track_ns')/n/1e6:.3f} мс/порция")
    if after.get('pipeline_timing'):
        text += "\n" + _pipeline_summary(before, after)
    return prefix + text


def _stage_times(before, after, stage):
    count = after.get(stage+'_n', 0) - before.get(stage+'_n', 0)
    ns = after.get(stage+'_sum_ns', 0) - before.get(stage+'_sum_ns', 0)
    mean = ns / count / 1e6 if count > 0 else 0.0
    return f'{mean:.2f}/{after.get(stage+"_max_ns", 0) / 1e6:.2f}'


def _capture_summary(before, after):
    stages = (("SDK", "cam_sdk"), ("ДоВызова", "cam_host"),
              ("Коррекция", "cam_correct"), ("Интервал", "cam_interval"))
    times = " ".join(f"{label}={_stage_times(before, after, stage)}" for label, stage in stages)
    late = after.get('capture_late', 0) - before.get('capture_late', 0)
    return f"  ЗАХВАТ мс сред/макс с начала сессии: {times}, длинных={late}"


def _pipeline_summary(before, after):
    """Compact stage costs. Maxima are since session start, averages are deltas.

    Counters are single-writer and sampled without interrupting the detector.
    Per-stage timings may overlap: CPU is a subset of wall STREAM time,
    and mask/track/callback are subsets of STREAM wall time.
    """
    if not after or not after.get('pipeline_timing'):
        return ''
    before = before or {}
    def fmt(stage):
        return _stage_times(before, after, stage)
    pieces = after.get('stream_pieces', 0) - before.get('stream_pieces', 0)
    if pieces > 0:
        mask = (after.get('stream_mask_ns', 0) - before.get('stream_mask_ns', 0)) / pieces / 1e6
        track = (after.get('stream_track_ns', 0) - before.get('stream_track_ns', 0)) / pieces / 1e6
    else:
        mask = track = 0.0
    ncb = after.get('stream_onrun_n', 0) - before.get('stream_onrun_n', 0)
    cb = ((after.get('stream_onrun_sum_ns', 0) - before.get('stream_onrun_sum_ns', 0))
          / ncb / 1e6 if ncb else 0.0)
    nsnap = after.get('snapshot_n', 0) - before.get('snapshot_n', 0)
    snap = ((after.get('snapshot_sum_ns', 0) - before.get('snapshot_sum_ns', 0))
            / nsnap / 1e6 if nsnap else 0.0)
    return (f'  ПРОФИЛЬ мс сред/макс*: ОчКам={fmt("cam_queue")} '
            f'Возраст={fmt("cam_age")} Граф={fmt("graph")} '
            f'STREAM={fmt("feed")} CPU={fmt("feed_cpu")} '
            f'буферОчМакс={after.get("pipeline_pending_max", 0)}\n'
            f'  STREAM мс: Маска={mask:.3f}/{after.get("stream_mask_max_ns", 0)/1e6:.3f} '
            f'Трек={track:.3f}/{after.get("stream_track_max_ns", 0)/1e6:.3f} '
            f'Колбэк={cb:.3f}/{after.get("stream_onrun_max_ns", 0)/1e6:.3f} '
            f'Сним={snap:.3f}/{after.get("snapshot_max_ns", 0)/1e6:.3f} '
            f'(колбэков={ncb}, снимков={nsnap}; *макс с начала сессии)')


# --------------------------------------------------------------------------
# Старт и стоп
# --------------------------------------------------------------------------

def _read_params():
    """Задержка из регистра 11 и длительность из регистра 10."""
    global _duration_ms, _delay_ms, _units
    _duration_ms = (int(REGISTERS.get(DURATION_REG, 0) or 0)
                    * (float(CFG["duration_tick_ms"]) or 1.0))
    _delay_ms = (int(REGISTERS.get(DELAY_REG, 0) or 0)
                 * (float(CFG["delay_tick_ms"]) or 1.0))
    per = float(CFG["ms_per_duration_unit"]) or 1.0
    _units = max(1, min(valves.MAX_DURATION, round(_duration_ms / per)))
    if _duration_ms / per > valves.MAX_DURATION:
        print(f"сортировка: длительность {_duration_ms:g} мс больше, чем "
              f"помещается в кадр ({valves.MAX_DURATION} единиц по "
              f"{per:g} мс), отправляю {valves.MAX_DURATION}")


def _params_text():
    """Регистры 10 и 11 вместе с тем, сколько это в миллисекундах."""
    anchor = (f"{PROCESSING_BUDGET_MS + _delay_ms:g} мс от центра "
              f"(бюджет {PROCESSING_BUDGET_MS:g} + поправка {_delay_ms:g} мс)"
              if CENTER_VALVE_TIMING else f"{_delay_ms:g} мс после камеры")
    return (f"открывать на {_duration_ms:g} мс (регистр {DURATION_REG} = "
            f"{REGISTERS.get(DURATION_REG, 0)}, в кадр {_units}), через "
            f"{anchor} (регистр {DELAY_REG} = {REGISTERS.get(DELAY_REG, 0)})")


def _check_layout(zones):
    """
    Где стоят клапаны и сходится ли их число с платой.

    Раскладку присылает приложение (запись в 20237), сервер хранит её в
    valves.json. Если приложение настроено на другую машину или другой тип
    камеры, число и шаг клапанов будут не те - и предметы станут отбиваться
    не своими клапанами. Снаружи это похоже на "клапаны бьют не туда",
    поэтому говорим об этом прямо, на старте.
    """
    n = len(zones)
    if not n:
        print("сортировка: ВНИМАНИЕ - координат клапанов нет, отбивать "
              "нечем. Пришлите раскладку из приложения")
        return
    from . import line_camera
    pts, source = _valve_points()
    xs = sorted(x for x, _ in pts)
    step = (xs[-1] - xs[0]) / (n - 1) if n > 1 else 0
    first = min(pts, key=lambda p: p[1])[0]
    last = max(pts, key=lambda p: p[1])[0]
    if LOG_POSITIONS:
        print(f"сортировка: клапаны по координатам ({source}) - {n} шт., "
              f"клапан 1 на x {first:.0f}, клапан {n} на x {last:.0f}, шаг "
              f"{step:.1f}; на плате подключено {valves.VALVE_COUNT}; "
              f"предметы ищутся в столбцах {line_camera.X0}..{line_camera.X1}")
        axis = _mirror_axis()
        print("сортировка: инверсия позиции " +
              ("выключена (mirror_x)" if axis is None else
               f"ВКЛЮЧЕНА, ось x {axis:.1f}: предмет слева на снимке отбивается "
               f"клапанами справа"))
    if n != valves.VALVE_COUNT:
        print(f"сортировка: ВНИМАНИЕ - приложение прислало {n} клапанов, а "
              f"на плате {valves.VALVE_COUNT}. Зоны стоят не на своих "
              f"местах, часть из них ведёт на несуществующие клапаны: "
              f"предметы будут отбиваться не там или не отбиваться. "
              f"Проверьте тип камеры и число клапанов в приложении и "
              f"пришлите раскладку заново")
    if xs[0] < 0 or xs[-1] > 2047:
        print(f"сортировка: ВНИМАНИЕ - координаты клапанов выходят за "
              f"0..2047, то есть за ширину сенсора: в приложении, похоже, "
              f"выбрана камера с другой матрицей")


def _start():
    global _active, _session, _saved, _started_at, _camera_base, _pipeline_previous, _logger_base, _summary_at, _stats, _total
    from . import capture
    from . import line_camera
    if capture.MODE != capture.MODE_LINE_CAMERA:
        print("сортировка: не запущена - в capture.py режим съёмки не "
              "линейная камера (MODE = 1, картинка с диска)")
        return
    from . import logger
    with _lock:
        if len(_ready_cores) != len(NPU_CORES):
            print(f"сортировка: старт отложен, прогреты ядра {sorted(_ready_cores)} "
                  f"из {NPU_CORES}; " +
                  (f"ошибка: {_classifier_error}; исправьте её и перезапустите сервер"
                   if _classifier_error else "повторите старт после прогрева"))
            return
        _session += 1
        _events.clear()
        _saved = 0
        _read_params()
        _stats = _Stats()
        _total = _Stats()
        _started_at = _summary_at = time.monotonic()
        line_camera.reset_sorting_profile()
        _camera_base = line_camera.sorting_metrics()
        _pipeline_previous = _camera_base
        _logger_base = logger.dropped_count()
        _gc_monitor.start()
        _active = True
    session = _session
    zones = valve_zones()
    reject = list(CFG["reject_classes"])
    print(f"=== СОРТИРОВКА: СТАРТ | сессия={session} ===")
    print(f"  Вход сети: {line_camera.CROP_CORRECTION} | "
          f"class0_threshold={CFG['class0_threshold']} min_confidence={CFG['min_confidence']} "
          f"reject_classes={reject}")
    cam = _camera_base or {}
    rate = cam.get('capture_rate', line_camera.FIXED_RATE) * line_camera.SENSOR_ROWS
    exposure = cam.get('exposure_ms', line_camera.EXPOSURE_MS)
    source = "по SDK" if cam else "задано"
    print(f"  Камера: {cam.get('width', '?')}x{cam.get('chunk_rows', '?')} | "
          f"LINES={line_camera.LINES} PROC_ROWS={line_camera.PROC_ROWS} | "
          f"{source} {rate:g} строк/с | выдержка={exposure * 1000:.2f} мкс")
    print(f"  Вырезание: {f'{line_camera.CUT_WORKERS} worker + очередь' if (line_camera.CUT_ASYNC and line_camera.STREAM_TRACKING) else 'синхронно'} | "
          f"очередь={line_camera.CUT_QUEUE_SIZE} | "
          f"NPU-предупреждение от {NPU_WARN_MS:g} мс | "
          f"профиль стадий={'ON' if PIPELINE_TIMING else 'OFF'}")
    print(f"  Детектор: {'STREAM' if line_camera.STREAM_TRACKING else 'SERIES'} | "
          f"ROI={line_camera.X0}..{line_camera.X1} TH={line_camera.TH} "
          f"GAP={line_camera.GAP_ROWS} MIN_ROWS={line_camera.MIN_ROWS} MIN_AREA={line_camera.MIN_AREA} "
          f"LINK_X={line_camera.STREAM_LINK_X} MIN_RUN={line_camera.STREAM_MIN_RUN}")
    print(f"  STREAM оптимизации: до снимка={'ON' if line_camera.STREAM_TRACK_PREFILTER else 'OFF'} "
          f"полоса снимка={'ON' if line_camera.STREAM_SNAPSHOT_BAND else 'OFF'} "
          f"индекс TRACK={'ON' if line_camera.STREAM_TRACK_INDEX else 'OFF'}")
    model = _classifier
    if model is not None:
        print(f"  YAML={model.config_path} | {model.resize_spec} | {QUALITY}")
        print(f"  detail={model.detail_mode}, train_min_area={model.train_min_area}")
        if model.train_min_area and (QUALITY.mode != 'skip' or QUALITY.min_area != model.train_min_area):
            print('  Внимание: отбор по площади на сортировке отличается от train')
        if (model.class_rule is not None and reject == ['0']
                and float(CFG['min_confidence']) > model.class_rule[1]):
            print(f"  Для отбоя класса 0 нужен P(0) >= {CFG['min_confidence']} из-за min_confidence")
    print(f"  Модель: {f'{model.width}x{model.height} {model.color_space.upper()} | классы={model.classes}' if model is not None else 'не готова'} "
          f"| отбиваем={reject}")
    print(f"  Клапаны: {len(zones)} | задержка={_delay_ms:.2f} мс | импульс={_duration_ms:.2f} мс "
          f"| инверсия={'ON' if CFG['mirror_x'] else 'OFF'}")
    if CENTER_VALVE_TIMING:
        print(f"  Клапаны по центру: {_params_text()} | "
              f"допуск опоздания={CENTROID_LATE_MS:g} мс")
    _check_layout(zones)
    if _classifier_error:
        print(f"сортировка: сеть недоступна - {_classifier_error}. "
              f"Предметы будут считаться, но не отбиваться")
    elif _classifier is not None:
        unknown = [c for c in reject if c not in _classifier.classes]
        if unknown:
            print(f"сортировка: классов {unknown} нет в модели (есть "
                  f"{_classifier.classes}) - они не отбьются никогда")
    if line_camera.failed():
        print(f"сортировка: камера недоступна ({line_camera.status()})")
    elif not line_camera.ready():
        print("сортировка: камера ещё не готова, предметы пойдут, как "
              "только она поднимется")
    diag_params = {k:getattr(line_camera,k) for k in
        ('X0','X1','LINES','PROC_ROWS','FIXED_RATE','ROWS_PER_SEC','TH','GAP_ROWS',
         'MIN_ROWS','MIN_AREA','STREAM_LINK_X','STREAM_MIN_RUN','OPEN_K','CLOSE_K','EDGE_OLD','MEDIAN_KERNEL')}
    diag_params.update(delay_ms=_delay_ms, duration_ms=_duration_ms,
                       reject_classes=reject, mirror_x=bool(CFG['mirror_x']))
    if CENTER_VALVE_TIMING:
        diag_params.update(valve_timing=CFG["valve_timing"],
                           processing_budget_ms=PROCESSING_BUDGET_MS,
                           centroid_late_ms=CENTROID_LATE_MS)
    diag.start(session, line_camera._camera, diag_params)
    npu_size = None
    if line_camera.CUT_PREPARE_NPU:
        if (line_camera.STREAM_TRACKING and line_camera.CUT_ASYNC
                and line_camera.CUT_BACKEND == "cpp" and model is not None
                and model.prepare_backend == "cpp"
                and not CFG["save_dir"] and diag.current() is None):
            npu_size = (model.width, model.height, model.resize_spec.cap, QUALITY.mode != 'off')
            print(f"  CUT_PREPARE_NPU=ON | RGB {model.width}x{model.height}")
        else:
            print("  CUT_PREPARE_NPU=OFF | нужен STREAM async, cut=cpp, "
                  "npu_prepare_backend=cpp, без диагностики и сохранения вырезок")
    line_camera.set_object_sink(lambda objs, edge: _on_objects(objs, edge, session),
                                npu_size=npu_size)


def _stop(why):
    global _active
    from . import line_camera
    from . import logger
    with _lock:
        if not _active:
            return
        _active = False
        cancelled = len(_events)
        _events.clear()
        _events_cv.notify_all()
        after = line_camera.sorting_metrics()
        line_camera.set_object_sink(None)
        # Снимок ровно на переходе в ожидание. Уже начавшийся SPI-вызов
        # может завершиться позже; показываем это отдельно.
        session = _session
        elapsed = time.monotonic() - _started_at
        total, before = _total, _camera_base
        inflight = _spi_inflight
        logs_dropped = logger.dropped_count() - _logger_base
        _gc_monitor.stop()
    print(f"=== СОРТИРОВКА: СТОП ({why}) | сессия={session} ===")
    print(f"  Длительность: {elapsed:.2f} сек")
    print(total.line())
    if total.latency:
        within = sum(value <= 10 for value in total.latency)
        n = len(total.latency)
        print(f"GC AB decision_le_10ms={within}/{n} ({100*within/n:.2f}%) "
              f"p95_ms={np.percentile(total.latency, 95):.2f} "
              f"p99_ms={np.percentile(total.latency, 99):.2f} no_time={total.no_time}")
    print(_camera_summary(before, after))
    print(f"  На стоп: отменено событий клапанов={cancelled} "
          f"SPI в работе={inflight} | пропущено строк лога={logs_dropped}")
    diag.stop()
    if why == f"регистр {COMMAND_REG} = 1":
        print("=== КАМЕРА: РЕЖИМ ОЖИДАНИЯ ===")
    else:
        print("=== СОРТИРОВКА НЕАКТИВНА ===")


def is_active():
    return _active


# --------------------------------------------------------------------------
# Записи из приложения
# --------------------------------------------------------------------------

def on_write(start, values):
    """Вызывается сервером на каждую запись, до capture.on_write."""
    global _next_mode
    n = len(values)

    if start in SORT_MARK_STARTS or any(lo <= start < hi
                                        for lo, hi in SORT_MARK_RANGES):
        _next_mode = "sorting"
    elif start in SHOOT_MARK_STARTS and n <= 4:
        _next_mode = "shooting"

    if start <= COMMAND_REG < start + n:
        cmd = values[COMMAND_REG - start]
        if cmd == COMMAND_START:
            # Приложение шлёт каждую запись дважды - второй старт
            # уже идущей сортировки ничего не меняет.
            if _next_mode == "sorting" and not _active:
                _start()
            _next_mode = None
        elif _active:
            _stop(f"регистр {COMMAND_REG} = {cmd}")

    if start <= SHOOT_TAG_REG < start + n and \
            values[SHOOT_TAG_REG - start] == SHOOT_TAG and _active:
        _stop("пришла метка съёмки")

    if _active and (start <= DURATION_REG < start + n
                    or start <= DELAY_REG < start + n):
        with _lock:
            was = (_duration_ms, _delay_ms)
            _read_params()
            if (_duration_ms, _delay_ms) != was:
                print(f"сортировка: теперь {_params_text()}")


# --------------------------------------------------------------------------
# Предметы от камеры
# --------------------------------------------------------------------------

def _on_objects(objs, at_edge, session):
    """Из потока детекции: только положить в очередь и вернуться."""
    with _lock:
        if not _active or session != _session:
            return
        if at_edge:
            _count("at_edge", at_edge)
        if not objs:
            return
        try:
            received = time.monotonic()
            if len(NPU_CORES) == 1:
                _objects.put_nowait((session, received, objs))
            else:
                # Producers hold _lock. Consumers can only increase free capacity.
                if len(objs) > _objects.maxsize - _objects.qsize():
                    raise queue.Full
                for obj in objs:
                    _objects.put_nowait((session, received, (obj,)))
            _count("queued", len(objs))
            for stats in (_stats, _total):
                stats.npu_pending += len(objs)
                stats.npu_peak = max(stats.npu_peak, stats.npu_pending)
                stats.npu_bundle_peak = max(stats.npu_bundle_peak, _objects.qsize())
        except queue.Full:
            _count("dropped", len(objs))


def _save_crop(crop, name, conf, session):
    global _saved
    if not CFG["save_dir"]:
        return
    with _lock:
        if session != _session or not _active or _saved >= int(CFG["save_limit"]):
            return
        index = _saved
        _saved += 1
    d = CFG["save_dir"]
    if Path(d) == Path("crops"):
        d = RUNS_DIR / "crops"
    if not os.path.isabs(d):
        d = os.path.join(HERE, d)
    d = os.path.join(d, name)
    os.makedirs(d, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    cv2.imwrite(os.path.join(d, f"{stamp}_s{session}_{index:04d}_{conf:.2f}.png"),
                crop)


def _cut_detail(obj, due, front):
    profile = obj.get("cut_profile") or {}
    fields = []
    for label, key in (("МаскаВыр", "mask_ms"), ("Морф", "morph_ms"),
                       ("Компон", "components_ms"), ("Кроп", "crop_ms")):
        value = profile.get(key)
        fields.append(f"{label}={value:.2f}" if value is not None else f"{label}=—")
    for label, key in (("ВходCPP", "bridge_prep_ms"),
                       ("ВызовCPP", "bridge_call_ms"),
                       ("ЭкспCPP", "bridge_export_ms"),
                       ("ОбъектыCPP", "bridge_objects_ms"),
                       ("МетаCPP", "bridge_metadata_ms"),
                       ("ОсвCPP", "bridge_cleanup_ms"),
                       ("ПодгВырCPP", "cut_prepare_ms")):
        if key in profile:
            fields.append(f"{label}={profile[key]:.2f}")
    for label, key in (("ОстВход", "cut_started_at"), ("ОстВыход", "cut_finished_at")):
        stamp = obj.get(key)
        if due is None or front is None or stamp is None:
            fields.append(f"{label}=—")
        else:
            fields.append(f"{label}={(due - stamp) * 1000:+.2f}")
    return " [" + " ".join(fields) + "]"


def _decide(obj, received, session, model, core):
    """Классификация и постановка команды отброса на назначенное время."""
    with _lock:
        if not _active or session != _session:
            return
        if model is None:
            _count("seen")
            _count("unknown")
            return
    npu_input = obj.get("npu_input")
    crop = obj["crop"] if npu_input is None else None
    post_area, small = None, False
    if QUALITY.mode != 'off':
        post_area = obj['post_area'] if npu_input is not None else foreground_area(crop)
        small, skip = QUALITY.check(post_area)
        if skip:
            with _lock:
                if not _active or session != _session:
                    return
                _count('seen')
                _count('post_small')
                _count('post_skipped')
                if LOG_OBJECTS:
                    print(f"  МАЛЫЙ #{_total.seen:04d} track={obj.get('track_id')} "
                          f"area={obj['area']} post_area={post_area} без NPU и клапанов")
            return
    nn_start_mono_ns = time.monotonic_ns()
    t_nn = time.monotonic()
    if npu_input is not None:
        name, conf, npu_detail = model.classify_timed(npu_input=npu_input)
    elif hasattr(model, 'classify_timed'):
        name, conf, npu_detail = model.classify_timed(crop)
    else:
        name, conf = model(crop)
        npu_detail = {}
    t_nn_end = time.monotonic()
    nn_end_mono_ns = time.monotonic_ns()
    nn_ms = (t_nn_end - t_nn) * 1000
    if nn_ms >= NPU_WARN_MS:
        print(f'  NPU ДОЛГО: {nn_ms:.2f} мс | core={core} '
              f'track={obj.get("track_id")} row0={obj.get("row0")} '
              f'mono_start_ns={nn_start_mono_ns} mono_end_ns={nn_end_mono_ns} | '
              f'подготовка={npu_detail.get("Подг", 0):.2f} '
              f'RKNN={npu_detail.get("RKNN", nn_ms):.2f} '
              f'результат={npu_detail.get("Рез", 0):.2f} '
              f'CPU в RKNN={npu_detail.get("RKNN_CPU", 0):.2f} мс')
    if crop is not None:
        _save_crop(crop, name, conf, session)

    # Статистику по-прежнему считаем от первой строки.
    actual_front = obj.get("t_front")
    t_front = actual_front if actual_front is not None else received
    t_center = obj.get("t_center") if CENTER_VALVE_TIMING else None
    t_last = obj.get("t_last")
    t_found = obj.get("t_found")
    cut_end = obj.get("t_cut_end")
    parts = {"NPU": nn_ms, "Оч": (t_nn - (cut_end if cut_end is not None else received)) * 1000}
    parts.update({k: npu_detail[k] for k in ("Подг", "RKNN", "Рез") if k in npu_detail})
    if obj.get("cut_ms") is not None:
        parts["Выр"] = obj["cut_ms"]
    if obj.get("cut_wait_ms") is not None:
        parts["ВырОч"] = obj['cut_wait_ms']
    if obj.get('cut_order_wait_ms') is not None:
        parts['ВырПор'] = obj['cut_order_wait_ms']
    if PIPELINE_TIMING:
        # Do not shadow `name`: it is the RKNN class label used to decide
        # whether the object must be rejected by the valves.
        for metric_name, key in (("КамОч", "camera_queue_ms"),
                                 ("КамОчЗак", "camera_finish_queue_ms"),
                                 ("Возраст", "camera_age_ms"),
                                 ("ВозрастЗак", "camera_finish_age_ms"),
                                 ("Сним", "snapshot_ms"),
                                 ("СнимCPU", "snapshot_cpu_ms")):
            if obj.get(key) is not None:
                parts[metric_name] = obj[key]
    if actual_front is not None and t_last is not None:
        parts["Сбор"] = (t_last - actual_front) * 1000
        if t_found is not None:
            parts["Дет"] = (t_found - t_last) * 1000
    x0, x1, where = object_position(obj)
    hit = valves_for(x0, x1, valve_zones())

    with _lock:
        if not _active or session != _session:
            return
        now = time.monotonic()
        lat = (now - t_front) * 1000
        if actual_front is not None and all(k in parts for k in ("Сбор", "Дет", "Выр", "Оч", "NPU")):
            # The detailed NPU stages are a *breakdown* of NPU, not extra
            # elapsed time; do not subtract them twice from the residual.
            parts["Проч"] = lat - sum(parts.get(k, 0) for k in
                ("Сбор", "Дет", "Сним", "ВырОч", "Выр", "ВырПор", "Оч", "NPU"))
        _count("seen")
        if npu_input is not None:
            _count("npu_prepared_in_cut")
        _stats.by_class[name] = _stats.by_class.get(name, 0) + 1
        _total.by_class[name] = _total.by_class.get(name, 0) + 1
        if actual_front is not None:
            _stats.latency.append(lat)
            _total.latency.append(lat)
        else:
            _count("no_time")
        for k, v in parts.items():
            _stats.parts[k].append(v)
            _total.parts[k].append(v)
        number = _total.seen
        if CENTER_VALVE_TIMING:
            due = (None if t_center is None else
                   t_center + (PROCESSING_BUDGET_MS + _delay_ms) / 1000)
            late_limit = CENTROID_LATE_MS
        else:
            due = t_front + _delay_ms / 1000
            late_limit = float(CFG["late_limit_ms"])
        wait = (due - now) * 1000 if due is not None else None
        event_id = None
        reject = name in CFG["reject_classes"]
        budget_over = (lat > PROCESSING_BUDGET_MS
                       if CENTER_VALVE_TIMING and reject and actual_front is not None else None)
        if budget_over is not None:
            _count("budget_measured")
            if budget_over:
                _count("budget_over")
        if not reject:
            status = "ПРОХОД"
        elif conf < float(CFG["min_confidence"]):
            _count("low_conf")
            status = "НЕ ОТПРАВЛЕН: уверенность"
        elif not hit:
            _count("no_valve")
            status = "НЕ ОТПРАВЛЕН: вне клапанов"
        elif due is None:
            _count("no_center_time")
            status = "НЕ ОТПРАВЛЕН: нет времени центра"
        elif wait < -late_limit:
            _count("too_late")
            status = f"НЕ ОТПРАВЛЕН +{-wait:.2f}"
        else:
            _count("rejected")
            event_id = next(_seq)
            heapq.heappush(_events, (due, event_id, hit, _units, session, number))
            _events_cv.notify()
            if wait < 0:
                _count("late")
                status = f"ПОЗДНО +{-wait:.2f}"
            else:
                status = f"OK +{wait:.2f}"
        if actual_front is None and not CENTER_VALVE_TIMING:
            status += " [нет метки камеры; срок от очереди]"
        if small:
            _count('post_small')
            for stats in (_stats, _total):
                counts = stats.post_small_class
                counts[name] = counts.get(name, 0) + 1
            if event_id is not None:
                _count('post_small_queued')
        rec = diag.current()
        if rec is not None and rec.session == session:
            try:
                rec.decision(obj.get('_diag_entry'), dict(number=number, track_id=obj.get('track_id'),
                    x0=obj['x0'], x1=obj['x1'], row0=obj['row0'], row1=obj['row1'], area=obj['area'],
                    cls=str(name), confidence=float(conf), post_area=post_area, parts=parts, latency_ms=lat,
                    status=status, valves=list(hit), event_id=event_id, due=due, decision=now,
                    center_row=obj.get("center_row"), t_center=t_center, budget_over=budget_over))
            except Exception as e:
                rec.error(e)
        if ASSEMBLY_WARN_MS and parts.get('Сбор', 0) > ASSEMBLY_WARN_MS:
            row0, row1 = obj['row0'], obj['row1']
            rows = row1 - row0
            rate = obj.get('camera_rows_per_sec') or 0
            expected_ms = (max(0, rows - 1) * 1000 / rate
                           if rate > 0 else None)
            expected = (f'{expected_ms:.2f}' if expected_ms is not None else '—')
            drift = (f'{parts["Сбор"] - expected_ms:+.2f}'
                     if expected_ms is not None else '—')
            close_ms = ((t_found - actual_front) * 1000
                        if t_found is not None and actual_front is not None else None)
            after_last_ms = ((t_found - t_last) * 1000
                             if t_found is not None and t_last is not None else None)
            track_lo = obj.get('track_row0')
            track_hi = obj.get('track_row1')
            track_span = (f'{track_lo}:{track_hi} ({track_hi - track_lo} строк)'
                          if track_lo is not None and track_hi is not None else '—')
            close = f'{close_ms:.2f}' if close_ms is not None else '—'
            after_last = (f'{after_last_ms:.2f}'
                          if after_last_ms is not None else '—')
            print(f'  СБОР ДОЛГО: #{number:04d} track={obj.get("track_id")} '
                  f'объект={row0}:{row1} ({rows} строк) трек={track_span} '
                  f'скорость={rate:.0f} строк/с '
                  f'Сбор={parts["Сбор"]:.2f} мс расчёт={expected} мс '
                  f'разница={drift} мс '
                  f'до_закрытия={close} мс '
                  f'после_последней={after_last} мс')
        if LOG_OBJECTS:
            fmt = lambda k: f"{parts[k]:.2f}" if k in parts else "—"
            stages = " ".join(f"{k}={fmt(k)}" for k in
                ("Сбор", "Дет", "ВырОч", "Выр", "Оч", "NPU"))
            if PIPELINE_TIMING and PIPELINE_TIMING_EACH:
                stages += ' {' + ' '.join(f'{k}={fmt(k)}' for k in
                                       ("КамОч", "КамОчЗак", "Возраст", "Сним")) + '}'
                stages += _cut_detail(obj, due, actual_front)
            if NPU_DETAIL_EACH and npu_detail:
                stages += ' [' + ' '.join(f'{k}={fmt(k)}' for k in
                                      ("Подг", "RKNN", "Рез")) + ']'
            if abs(parts.get("Проч", 0)) >= .1:
                stages += f" Проч={fmt('Проч')}"
            total = f"{lat:.2f}" if actual_front is not None else "—"
            tail = f" | клапаны={_span(hit)} [{where}]" if LOG_POSITIONS else ""
            if CENTER_VALVE_TIMING and t_center is not None and actual_front is not None:
                tail += (f" | ЦентрY={obj['center_row']:.2f} "
                         f"ЦентрОтНач={(t_center - actual_front) * 1000:.2f} мс")
            if post_area is not None:
                tail += f" | track={obj.get('track_id')} area={obj['area']} post_area={post_area} small={int(small)}"
                tail += f" w={obj['x1']-obj['x0']} h={obj['row1']-obj['row0']}"
                if len(getattr(model, 'classes', ())) == 2 and '0' in model.classes:
                    tail += f" p0={conf if name == '0' else 1.0-conf:.6f}"
            job = obj.get('cut_job_id')
            job_label = (f" | Зад={job}/{obj.get('cut_component_id', 1)}"
                         if job is not None else "")
            print(f"#{number:04d}{job_label} | Ядро={core} | Кл={name} {conf*100:.1f}% | {stages} | "
                  f"Итог={total} мс | {status}{tail}")


def _worker(core):
    """Поток сети: грузит модель один раз, затем разбирает очередь."""
    global _classifier, _classifier_error
    try:
        model = Classifier(core)
        model.warmup(core)
        with _lock:
            if core == NPU_CORES[0]:
                _classifier = model
            _ready_cores.add(core)
        print(f"NPU READY backend={model.backend} core={core} model={model.model} "
              f"input={model.width}x{model.height} color_space={model.color_space.upper()} "
              f"infer_ms={model.infer_ms:.2f}")
    except Exception as e:
        with _lock:
            _classifier_error = f"core={core}: {str(e) or type(e).__name__}"
        print(f"сортировка: сеть недоступна {_classifier_error}")
        return
    finally:
        with _init_cv:
            _init_done_cores.add(core)
            _init_cv.notify_all()

    while True:
        try:
            session, received, objs = _objects.get(timeout=1.0)
        except queue.Empty:
            session = None
        if session is not None and _active and session == _session:
            for obj in objs:
                with _lock:
                    if _active and session == _session:
                        for stats in (_stats, _total):
                            stats.npu_pending = max(0, stats.npu_pending - 1)
                try:
                    _decide(obj, received, session, model, core)
                except Exception as e:
                    with _lock:
                        if _active and session == _session:
                            _count("errors")
                    print(f"сортировка: ошибка при разборе предмета: {e!r}")



def _summary_worker():
    """Статистика отдельно от NPU: percentile не задерживает следующий crop."""
    global _summary_at, _stats, _pipeline_previous
    from . import line_camera
    while True:
        time.sleep(min(.25, SUMMARY_SEC))
        diag.poll_manual()
        snapshot = None
        now = time.monotonic()
        if now - _summary_at >= SUMMARY_SEC:
            with _lock:
                now = time.monotonic()
                if now - _summary_at >= SUMMARY_SEC:
                    if _active:
                        print(f"GC RSS session={_session} MiB={rss_mib():.2f}")
                    if LOG_SUMMARY and _active and (
                            _stats.seen or _stats.dropped or _stats.spi_errors
                            or _stats.errors or _stats.at_edge or _stats.fired
                            or _stats.spi_expired):
                        snapshot = (_session, now - _summary_at, _stats)
                    _stats = _Stats()
                    _summary_at = now
        if snapshot is not None:
            session, elapsed, stats = snapshot
            line = f"СВОДКА {elapsed:.1f} с | {stats.short()}"
            now_pipeline = line_camera.sorting_metrics() if PIPELINE_TIMING else None
            with _lock:
                if _active and session == _session:
                    if now_pipeline is not None and _pipeline_previous is not None:
                        line += "\n" + _capture_summary(_pipeline_previous, now_pipeline)
                        line += "\n" + _pipeline_summary(_pipeline_previous, now_pipeline)
                        _pipeline_previous = now_pipeline
                    print(line)


def _firer():
    """
    Поток клапанов ждёт срока SPI. В режиме centroid один кадр объединяет
    только команды с одинаковыми сроком и длительностью импульса.
    """
    global _spi_inflight
    merge = float(CFG["merge_ms"]) / 1000
    while True:
        with _lock:
            while not _events:
                _events_cv.wait()
            due = _events[0][0]
            now = time.monotonic()
            if due > now:
                _events_cv.wait(timeout=due - now)
                continue
            batch, units = set(), 0
            batch_dues = []
            batch_ids, batch_numbers = [], []
            batch_session = _session
            cutoff = due if CENTER_VALVE_TIMING else now + merge
            while _events and _events[0][0] <= cutoff:
                if CENTER_VALVE_TIMING and batch and _events[0][3] != units:
                    break
                event_due, event_id, hit, u, session, number = heapq.heappop(_events)
                if session == _session and _active:
                    batch.update(hit)
                    units = max(units, u)
                    batch_dues.append(event_due)
                    batch_ids.append(event_id)
                    batch_numbers.append(number)
            if batch:
                _spi_inflight += 1
        if batch:
            valve_numbers = sorted(batch)
            t_spi = time.monotonic()
            spi_expired = CENTER_VALVE_TIMING and t_spi > due + CENTROID_LATE_MS / 1000
            ok = False
            try:
                if not spi_expired:
                    ok = valves.fire_many(valve_numbers, units)
            except Exception as exc:
                print(f"SPI ERROR: {exc!r}")
            finally:
                with _lock:
                    _spi_inflight -= 1
                    if _active and batch_session == _session:
                        if spi_expired:
                            _count("spi_expired", len(batch_ids))
                        else:
                            _count("fired" if ok else "spi_errors")
                        if ok:
                            values = [(t_spi - d) * 1000 for d in batch_dues]
                            _stats.spi_late.extend(values)
                            _total.spi_late.extend(values)
            if spi_expired:
                numbers = ", ".join(f"#{n:04d}" for n in batch_numbers)
                print(f"SPI: сессия {batch_session}, просрочено {numbers} "
                      f"на {(t_spi - due) * 1000:.2f} мс")
                continue
            rec = diag.current()
            if rec is not None and rec.session == batch_session:
                try:
                    rec.spi(dict(event_ids=batch_ids, valves=valve_numbers, units=units,
                                 due=batch_dues, t_spi=t_spi, ok=bool(ok)))
                except Exception as e:
                    rec.error(e)
            if not ok:
                print("SPI ERROR: команда клапанам не отправлена")


def prepare():
    """При старте сервера: потоки сети и клапанов, загрузка модели."""
    if _threads:
        return
    jobs = [(_worker, (core,), "сортировка" if i == 0 else f"сортировка-{core}")
            for i, core in enumerate(NPU_CORES)]
    jobs.extend([(_firer, (), "клапаны"), (_summary_worker, (), "сводки")])
    for target, args, name in jobs:
        t = threading.Thread(target=target, args=args, daemon=True, name=name)
        t.start()
        _threads.append(t)
    # Сначала прогреваем модели, затем сервер начинает принимать команды.
    # При зависшем драйвере ожидание ограничено; _start() всё равно закрыт.
    with _init_cv:
        if not _init_cv.wait_for(lambda: len(_init_done_cores) == len(NPU_CORES),
                                 timeout=15.0):
            print(f"сортировка: ожидание прогрева NPU >15 с; готовы "
                  f"{sorted(_ready_cores)} из {NPU_CORES}")
