from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_runs(path: Path) -> dict[str, dict[str, object]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {run["id"]: run for run in payload["runs"]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Check deterministic retrieval regressions.")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=0.02)
    args = parser.parse_args()

    baseline = load_runs(args.baseline)
    candidate = load_runs(args.candidate)
    checked = 0
    failures: list[str] = []
    for run_id in ("bm25-lexical", "hashing-vector", "hashing-hybrid"):
        if run_id not in baseline or run_id not in candidate:
            failures.append(f"missing deterministic run: {run_id}")
            continue
        for metric in ("recall_at_3", "mean_reciprocal_rank"):
            before = float(baseline[run_id][metric])
            after = float(candidate[run_id][metric])
            checked += 1
            if before - after > args.tolerance:
                failures.append(
                    f"{run_id}.{metric} regressed from {before:.3f} to {after:.3f}"
                )

    if failures:
        raise SystemExit("\n".join(failures))
    print(f"Regression check passed: {checked} metrics within {args.tolerance:.3f}.")


if __name__ == "__main__":
    main()
