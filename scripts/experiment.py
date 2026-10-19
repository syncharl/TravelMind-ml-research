"""Compatibility entrypoint for the documented experiment command."""

import runpy
from pathlib import Path

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).with_name("run_benchmark.py")), run_name="__main__")
