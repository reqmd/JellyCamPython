"""Paths shared by the server and its tools."""

from pathlib import Path


SERVER_DIR = Path(__file__).resolve().parents[1]
CPP_BUILD_DIR = SERVER_DIR / "cpp" / "build"
