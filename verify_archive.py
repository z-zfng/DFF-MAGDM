"""Check the archived files and dataset sizes."""
import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def verify():
    entries = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for entry in entries:
        expected, name = entry.split("  ", 1)
        actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch: {name}")
    sizes = {
        "data/smartgrid_raw_normalized_324.csv": 324,
        "data/reference_rankings.csv": 10,
        "results/core/trajectory_nodes_648.csv": 648,
        "results/aggregation/all_method_summary.csv": 18,
        "results/decision/core_108_nodes.csv": 108,
        "results/decision/scenario_weights.csv": 12160,
        "results/input_perturbation/scenario_design.csv": 301,
        "results/input_perturbation/scenario_results.csv": 602,
        "data/input/results/scenario_weights.csv": 12160,
        "results/decision/decision_scenarios.csv": 24320,
        "results/aggregation/all_cell_metrics.csv": 648,
    }
    for name, expected in sizes.items():
        with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            next(reader)
            actual = sum(1 for _ in reader)
        if actual != expected:
            raise ValueError(f"Unexpected row count: {name}: {actual}")
    with (ROOT / "results/temporal_ablation/validation_summary.csv").open(encoding="utf-8-sig", newline="") as f:
        summary = next(csv.DictReader(f))
    if int(summary["scenario_count"]) != 12160 or int(summary["quality_pass"]) != 1:
        raise ValueError("Unexpected temporal ablation summary")
    print(f"ARCHIVE_CHECK_PASS: {len(entries)} files, {len(sizes)} tables, temporal summary")


if __name__ == "__main__":
    verify()
