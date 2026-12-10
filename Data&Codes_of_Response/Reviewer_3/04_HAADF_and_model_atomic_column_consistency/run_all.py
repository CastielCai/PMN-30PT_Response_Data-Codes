"""Run the complete 2-D tracing / RMSD pipeline and verify the published result.

    python run_all.py

Steps:
    1. register the reference lattice image onto each experimental image
    2. trace A- and B-site atom columns
    3. pair columns by lattice identity and compute the 2-D deviations
    4. draw Figure C and verify the statistics against the published values

The pipeline is deterministic; a full run takes about one minute on a laptop.
"""
from __future__ import annotations

import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))

import common  # noqa: E402
import step1_registration  # noqa: E402
import step2_tracing  # noqa: E402
import step3_pairing_rmsd  # noqa: E402
import step4_figure  # noqa: E402
import verify  # noqa: E402

PACKAGE_NAME = "PMNPT 2-D atom-column tracing and RMSD (Figure C)"
PACKAGE_VERSION = "1.0"


def environment() -> dict:
    import matplotlib
    import numpy
    import scipy

    return {
        "python": sys.version.split()[0],
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
    }


def main() -> int:
    started = time.perf_counter()
    common.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    steps = [
        ("step 1 - registration", step1_registration),
        ("step 2 - tracing", step2_tracing),
        ("step 3 - pairing and RMSD", step3_pairing_rmsd),
        ("step 4 - figure C", step4_figure),
    ]
    timings = {}
    for label, module in steps:
        tick = time.perf_counter()
        module.main()
        timings[label] = round(time.perf_counter() - tick, 2)
        print(f"[{label}] done in {timings[label]:.2f} s", flush=True)

    status = verify.main()

    inputs = sorted((common.INPUT_DIR).rglob("*"))
    outputs = sorted(common.OUTPUT_DIR.glob("*"))
    manifest = {
        "package": PACKAGE_NAME,
        "version": PACKAGE_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": environment(),
        "pixel_size_pm": common.PIXEL_SIZE_PM,
        "projections": list(common.PROJECTIONS),
        "configuration": {
            "registration": "masked normalised cross-correlation, rigid rotation + translation",
            "tracing": step2_tracing.CONFIG,
            "pairing": "fixed lattice identity, single common A+B rigid transform per projection",
            "histogram": f"{step4_figure.BIN_WIDTH_PM:.0f} pm bins up to {step4_figure.BIN_MAX_PM:.0f} pm",
        },
        "timings_seconds": timings,
        "total_seconds": round(time.perf_counter() - started, 2),
        "verification_status": "PASS" if status == 0 else "FAIL",
        "inputs": [{"path": str(p.relative_to(common.PACKAGE_ROOT)), "sha256": common.sha256_file(p)}
                   for p in inputs if p.is_file()],
        "outputs": [{"path": str(p.relative_to(common.PACKAGE_ROOT)), "sha256": common.sha256_file(p)}
                    for p in outputs if p.is_file() and p.name != "run_manifest.json"],
    }
    common.write_json(common.OUTPUT_DIR / "run_manifest.json", manifest)
    print(f"run finished in {manifest['total_seconds']} s; verification {manifest['verification_status']}", flush=True)
    return status


if __name__ == "__main__":
    sys.exit(main())
