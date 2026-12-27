"""Run the paper-only training recipe directly from the training archive."""

from pathlib import Path
import runpy
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if __name__ == "__main__":
    runpy.run_module("odorscout_dual.reproduce", run_name="__main__")
