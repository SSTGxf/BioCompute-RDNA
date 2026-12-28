"""Compare complete, single-run Apex stdout logs for the same workload."""
import argparse
import csv
import json
import math
import re
from pathlib import Path


def read(path):
    log = path.read_text(encoding="utf-8-sig", errors="replace")
    if log.split()[-1:] != ["PASS"] or log.count("CATALYST_METRICS ") != 1:
        raise ValueError(f"{path} needs one successful trainer invocation")
    metrics = json.loads(log.split("CATALYST_METRICS ")[1].splitlines()[0])
    for key, value in re.findall(r"\b((?:checkpoint_v3|v42_|phoenix_|precision_fallbacks|overflow_skips)\w*)=(\S+)", log):
        if key == "v42_arch":
            metrics[key] = value
        else:
            try:
                metrics[key] = float(value)
            except ValueError:
                continue
    for key in ("training_tokens", "end_to_end_tokens_per_second"):
        if not math.isfinite(metrics[key]) or metrics[key] <= 0:
            raise ValueError(f"Invalid {key}")
    return metrics


def compare(paths):
    rows = []
    for path in paths:
        row = read(path)
        if rows:
            for key in ("training_tokens", "v42_parameters", "v42_arch"):
                if row.get(key) != rows[0].get(key):
                    raise ValueError(f"Workload mismatch on {key}")
        tps = "end_to_end_tokens_per_second"
        baseline = rows[0][tps] if rows else row[tps]
        row.update(log=str(path), change_pct=100*(row[tps]/baseline-1),
                   regression=row[tps] < baseline)
        rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--out", default="phoenix")
    args = parser.parse_args()
    rows = compare(args.logs)
    Path(args.out+".json").write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf8")
    with open(args.out+".csv", "w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, sorted(set().union(*rows)))
        writer.writeheader()
        writer.writerows(rows)
