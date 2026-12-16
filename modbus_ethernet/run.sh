#!/bin/bash
#
# Запуск сервера. Вместо
#
#     LD_LIBRARY_PATH=/opt/ksjapi/arm64 python3 dsp_protocol.py
#
# достаточно:
#
#     ./run.sh                 сервер
#     ./run.sh graph           живой график с камеры (matplotlib)
#     ./run.sh camera          проверка камеры без сервера
#     ./run.sh selftest        детекция без железа
#
# Первая ошибка останавливает скрипт, необъявленная переменная - тоже.
set -euo pipefail

# Относительные аргументы инструментов считаются от каталога сервера.
cd "$(dirname "$(readlink -f "$0")")"

# Какой Python запускать. Из консоли это просто python3, а systemd не
# знает про pyenv и нашёл бы системный Python без cv2 и numpy - поэтому
# служба передаёт полный путь в переменной PYTHON.
PY="${PYTHON:-python3}"

# Чтобы libksjapi.so нашла свои плагины.
export LD_LIBRARY_PATH="/opt/ksjapi/arm64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

case "${1:-server}" in
    server)   exec "$PY" dsp_protocol.py "${@:2}" ;;
    graph)        exec "$PY" -m tools.camera_tools --graph "${@:2}" ;;
    camera)       exec "$PY" -m tools.camera_tools "${@:2}" ;;
    camera-web)   exec "$PY" -m tools.camera_web "${@:2}" ;;
    camera-rate)  exec "$PY" -m tools.camera_rate "${@:2}" ;;
    selftest)     exec "$PY" -m tools.camera_tools --selftest "${@:2}" ;;
    bench)        exec "$PY" -m tools.bench_modules "${@:2}" ;;
    replay-masks) exec "$PY" -m tools.replay_stream_masks "${@:2}" ;;
    valve-test)   exec "$PY" -m tools.valve_camera_test "${@:2}" ;;
    migrate-state) exec "$PY" -m tools.migrate_state "${@:2}" ;;
    *)
        echo "не знаю команды '$1'" >&2
        echo "можно: server (по умолчанию), graph, camera, camera-web, camera-rate, selftest, bench, replay-masks, valve-test, migrate-state" >&2
        exit 1
        ;;
esac
