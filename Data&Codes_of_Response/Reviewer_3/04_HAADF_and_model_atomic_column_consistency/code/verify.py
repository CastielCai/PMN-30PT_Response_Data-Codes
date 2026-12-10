"""Reproducibility check against the published statistics.

Compares ``output/pairing_summary.json`` with ``input/reference_results.json``:
pair counts must match exactly and RMS deviations must agree within 1e-6 pm.
Writes ``output/verification.json`` and exits with status 1 on failure.

Run:  python code/verify.py
"""
from __future__ import annotations

import sys

import common

RMSD_TOLERANCE_PM = 1e-6


def collect() -> list[dict]:
    reference = common.read_json(common.INPUT_DIR / "reference_results.json")
    summary = common.read_json(common.OUTPUT_DIR / "pairing_summary.json")
    checks = []
    for label, key, source in (
        ("projection 01", "projection_01", summary["projections"]["01"]["statistics"]),
        ("projection 05", "projection_05", summary["projections"]["05"]["statistics"]),
        ("pooled 01+05", "pooled_01_05", summary["pooled"]),
    ):
        for species in common.SPECIES:
            expected = reference[key][species]
            observed = source[species]
            checks.append(
                {
                    "quantity": f"{label} {species}-site RMSD (pm)",
                    "expected": expected["rmsd_pm"],
                    "observed": observed["rmsd_pm"],
                    "difference": abs(observed["rmsd_pm"] - expected["rmsd_pm"]),
                    "tolerance": RMSD_TOLERANCE_PM,
                    "pass": abs(observed["rmsd_pm"] - expected["rmsd_pm"]) <= RMSD_TOLERANCE_PM,
                }
            )
            checks.append(
                {
                    "quantity": f"{label} {species}-site number of pairs",
                    "expected": expected["n_pairs"],
                    "observed": observed["n_pairs"],
                    "difference": observed["n_pairs"] - expected["n_pairs"],
                    "tolerance": 0,
                    "pass": observed["n_pairs"] == expected["n_pairs"],
                }
            )
    return checks


def main() -> int:
    checks = collect()
    failed = [c for c in checks if not c["pass"]]
    report = {
        "status": "PASS" if not failed else "FAIL",
        "n_checks": len(checks),
        "n_failed": len(failed),
        "max_abs_rmsd_difference_pm": max(c["difference"] for c in checks if "RMSD" in c["quantity"]),
        "checks": checks,
    }
    common.write_json(common.OUTPUT_DIR / "verification.json", report)
    for check in checks:
        if "RMSD" in check["quantity"]:
            detail = f"observed {check['observed']:.6f} / expected {check['expected']:.6f} pm"
        else:
            detail = f"observed {check['observed']} / expected {check['expected']}"
        status = "PASS" if check["pass"] else "FAIL"
        print(f"{status}  {check['quantity']}: {detail}", flush=True)
    print(f"verification {report['status']} ({len(checks) - len(failed)}/{len(checks)} checks passed)", flush=True)
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
