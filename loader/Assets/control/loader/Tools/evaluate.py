#!/usr/bin/env python3
"""Score AGX work-cycle measurements against the plan's first-round targets."""
import argparse
import json
from pathlib import Path


def evaluate(report, target):
    rounds = report["rounds"]
    metrics = {
        "cycles": report["cycles"],
        "received_kg": sum(r["depositedKg"] for r in rounds),
        "min_capture_ratio": min((r["depositedKg"] / r["beforeDumpKg"] for r in rounds), default=0),
        "max_residual_ratio": max((r["residualKg"] / r["beforeDumpKg"] for r in rounds), default=1),
        "max_balance_ratio": max((abs(r["massErrorKg"]) / max(0.001, r["sourceLossKg"]) for r in rounds), default=1),
        "max_position_m": max((r["maximumPositionError"] for r in rounds), default=-1),
        "max_yaw_deg": max((r["maximumYawErrorDegrees"] for r in rounds), default=-1),
    }
    checks = {
        "completed": report["outcome"] == "completed" and report["cycles"] >= target,
        "no_forbidden_contact": report["contacts"] == 0 and report["groundContactFrames"] > 0,
        "loaded": bool(rounds) and all(r["pickedKg"] > 0 and r["beforeDumpKg"] > 0 for r in rounds),
        "bin_capture_at_least_90_percent": metrics["min_capture_ratio"] >= 0.9,
        "residual_at_most_5_percent": metrics["max_residual_ratio"] <= 0.05,
        "mass_balance_within_5_percent": metrics["max_balance_ratio"] <= 0.05,
        "parking_5cm_5deg": 0 <= metrics["max_position_m"] <= 0.05 and 0 <= metrics["max_yaw_deg"] <= 5,
        "tracking_rmse_8cm": 0 <= report["trackingRmse"] <= 0.08,
        "clearance_10cm": report["minTransitClearance"] >= 0.10,
        "mpc_p95_100ms": 0 <= report["mpcP95Ms"] < 100,
        "local_p95_500ms": 0 <= report["localP95Ms"] < 500,
    }
    return {"passed": all(checks.values()), "target": target, "checks": checks, "metrics": metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--cycles", type=int, default=10)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = evaluate(json.loads(args.report.read_text()), args.cycles)
    content = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(content)
    print(content, end="")
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
