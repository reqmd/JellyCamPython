"""Paths shared by the server and its tools."""

from pathlib import Path


SERVER_DIR = Path(__file__).resolve().parents[1]
CPP_BUILD_DIR = SERVER_DIR / "cpp" / "build"

STATE_DIR = SERVER_DIR / "state"
CALIBRATION_DIR = STATE_DIR / "calibration"
RUNS_DIR = SERVER_DIR / "runs"
SNAPSHOT_DIR = RUNS_DIR / "snapshots"


def existing_file(primary, *fallbacks):
    """Prefer the new location, but continue to read existing installations."""
    return next((path for path in (primary, *fallbacks) if path.is_file()), primary)


def calibration_input(path):
    return existing_file(path, SERVER_DIR / path.name)


def run_directory(value, default):
    """Move the standard directory; keep explicit custom locations working."""
    path = Path(value)
    return RUNS_DIR / path if path == Path(default) else SERVER_DIR / path
