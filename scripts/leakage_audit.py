#!/usr/bin/env python3
"""Count how much of each cellular training file the leakage rule removes.

Six of the ten refined-TrueOT guides appear in the Lazzarotto 2020 GUIDE-seq
panels, so training on those files unmodified scores the model partly on
guides it has already seen. Excluding them is the default in `qcrispr trueot`,
and this script reports the price: which files lose rows, and how many.

The answer is worth writing down rather than asserting, because it decides
whether pooling the earlier studies is a real gain or a leak. Run it as:

    python scripts/leakage_audit.py external/crispr_bulge/datasets

Writes results/cellular_leakage.tsv and prints the same table.
"""

from __future__ import annotations

import collections
import csv
import sys
from pathlib import Path

# Relative to the datasets directory passed on the command line.
CELLULAR = {
    "FullGUIDEseq": "FullGUIDEseq/include_on_targets/"
    "FullGUIDEseq_CR_Lazzarotto_2020_dataset.csv",
    "GUIDEseq": "GUIDEseq/include_on_targets/"
    "GUIDEseq_CR_Lazzarotto_2020_dataset.csv",
    "NewGUIDEseq": "NewGUIDEseq/include_on_targets/"
    "NewGUIDEseq_CR_Lazzarotto_2020_dataset.csv",
    "Tsai_2015": "Tsai_2015_GUIDE_seq.csv",
    "Chen_2017": "Chen_2017_GUIDE_seq.csv",
    "Listgarten_2018": "Listgarten_2018_GUIDE_seq.csv",
}
BENCHMARK = "Refined_TrueOT.csv"


def guide_counts(path: Path) -> collections.Counter:
    counts: collections.Counter = collections.Counter()
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            counts[row["sgRNA"]] += 1
    return counts


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    datasets = Path(argv[1])
    benchmark = set(guide_counts(datasets / BENCHMARK))

    out = Path(__file__).resolve().parent.parent / "results"
    out.mkdir(exist_ok=True)
    target = out / "cellular_leakage.tsv"

    header = ("dataset", "guides", "shared_with_benchmark", "rows", "rows_excluded")
    rows = []
    pooled: set[str] = set()
    for name, relative in CELLULAR.items():
        path = datasets / relative
        if not path.exists():
            print(f"missing, skipping: {path}", file=sys.stderr)
            continue
        counts = guide_counts(path)
        shared = set(counts) & benchmark
        rows.append(
            (
                name,
                len(counts),
                len(shared),
                sum(counts.values()),
                sum(counts[g] for g in shared),
            )
        )
        pooled |= set(counts)

    with open(target, "w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(header)
        writer.writerows(rows)

    width = max(len(r[0]) for r in rows)
    print(f"{'dataset':{width}s} {'guides':>7} {'shared':>7} {'rows':>11} {'excluded':>11}")
    for name, guides, shared, total, lost in rows:
        print(f"{name:{width}s} {guides:7d} {shared:7d} {total:11,d} {lost:11,d}")
    print()
    print(f"benchmark guides: {len(benchmark)}")
    print(f"distinct guides across the pool: {len(pooled)}")
    print(f"excluded from training: {len(pooled & benchmark)}")
    print(f"benchmark guides in no cellular file: {len(benchmark - pooled)}")
    print(f"\nwrote {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
