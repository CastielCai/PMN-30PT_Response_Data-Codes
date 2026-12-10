"""Run the analysis using the shared MD input folder."""
from pathlib import Path
import runpy

if __name__ == "__main__":
    directory = Path(__file__).resolve().parent
    runpy.run_path(str(directory / "compute_statistics.py"), run_name="__main__")
    runpy.run_path(str(directory / "build_figure.py"), run_name="__main__")
