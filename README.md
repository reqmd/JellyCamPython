# JellyCamPython

Сервер сортировки для линейной камеры Jelly4 и Orange Pi. Принимает команды
HMI по Modbus UDP и управляет клапанами по SPI.

| Каталог | Назначение |
|---|---|
| `modbus_ethernet/server/` | Сервер, захват, трекинг, сортировка, клапаны и запись диагностики. |
| `modbus_ethernet/server/backends/` | Python-обёртки C++ модулей. |
| `modbus_ethernet/cpp/` | Исходники, Makefile и [инструкция по сборке](modbus_ethernet/cpp/README.md). |
| `modbus_ethernet/tools/` | Калибровка камеры, проверки железа, бенчмарки и воспроизведение масок. |
| `modbus_ethernet/tests/` | Проверки совпадения Python и C++. |
| `modbus_ethernet/state/` | Локальные координаты клапанов, калибровки и вырезка для прогрева. |
| `modbus_ethernet/runs/` | Логи, снимки, вырезки, диагностические записи и маски. |
| `ml/` | Обучение, конвертация и измерения моделей. |
| `deploy/rk3588-spi/` | Оверлей SPI0 и установочные скрипты платы. |

## Запуск на Orange Pi

Настройки сервера читаются из `modbus_ethernet/config.json` или
`modbus_ethernet/config.yaml`. По умолчанию описание модели находится в
`models.yaml` в корне репозитория, а относительный путь к `.rknn` считается
от этого файла. Сохраните рабочие `models.yaml` и `output/` на плате.

```bash
cd modbus_ethernet
make -C cpp -j2
./run.sh
```

Для systemd используется `./install_service.sh`. Существующая служба
`dsp`, настроенная на этот каталог, по-прежнему вызывает `run.sh`.
Лог сервера записывается в `runs/logs/`.

## Перенос локальных файлов со старой структуры

До обновления сохраните рабочий `modbus_ethernet/valves.json` вне
репозитория, если HMI меняла координаты. Этот файл раньше отслеживался
Git. После обновления остановите сервер на время копирования и выполните
из `modbus_ethernet/`:

```bash
./run.sh migrate-state --source /путь/к/резервной-копии
./run.sh migrate-state
```

Первая команда берёт сохранённые координаты. Вторая подбирает оставшиеся
локальные калибровки, `warmup/` и `capture.png` на старых местах.
Копирование пропускает уже существующие файлы в `state/`, а источники
можно использовать как резервные копии. Если локальных координат пока нет,
сервер использует прежнюю раскладку из `defaults/valves.json`. При записи
из HMI рабочий файл создаётся в `state/valves.json`. Пользовательский
путь `storage.valve_file` продолжает действовать.

## Ручные проверки

Из `modbus_ethernet/`, при остановленном сервере для команд, открывающих
камеру или SPI:

```bash
./run.sh selftest
./run.sh graph
./run.sh camera --snap 3
./run.sh valve-test --dry-run
python3 -m tests.test_tracker_parity
python3 -m tests.test_cut_parity
python3 -m tests.test_prepare_parity
./run.sh replay-masks runs/mask_captures/stream_masks_ИМЯ.npz
```

Снимки и график калибровки сохраняются в `runs/snapshots/`.

Для накопительной съёмки из HMI или через `./run.sh camera` добавьте
объект `capture_batch` в существующую секцию `camera` конфига:

```json
"capture_batch": {
  "enabled": true,
  "expected_grains": 20,
  "min_fill_percent": 50
}
```

Затем перезапустите программу.
`expected_grains` задаёт ожидаемое число выделенных зёрен, а
`min_fill_percent` — долю занятых строк итогового кадра (50% — это 256 из
512 строк). Пустые промежутки между группами сокращаются. Если следующая
группа целиком не помещается, кадр с достаточным заполнением отдаётся с
фактически собранным количеством. Обычный режим выбирается через
`enabled: false`.

## Работа с моделями

Команды запускаются из корня репозитория:

```bash
python3 ml/train.py
python3 ml/convert.py --config models.yaml
python3 ml/test.py --config models.yaml
python3 ml/bench_rknn.py --config models.yaml
```

Обучение и конвертация ищут данные в `ml/data/data_for_nn/`, а при их
отсутствии используют прежнее `linux/data/data_for_nn/`. Новые веса
PyTorch сохраняются в `ml/models/`. Пути `models.yaml`, `onnx/` и
`output/` для модели и её экспорта сохраняются.
