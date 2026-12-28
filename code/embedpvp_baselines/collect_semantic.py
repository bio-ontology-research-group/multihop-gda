"""Collect unchanged Groovy full-row exports into common evaluator bundles."""

import argparse
from pathlib import Path

import numpy as np

from evaluate import identities, reference_stats


def load(path, genes):
    cases, rows = [], []
    with path.open() as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 3 + len(genes):
                raise ValueError("Semantic export row dimension mismatch")
            cases.append(fields[1])
            rows.append([float(value) for value in fields[3:]])
    cases = identities(cases, "semantic cases")
    values = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite semantic scores")
    if path.with_name(path.name + ".candidates.txt").read_text().splitlines() != genes:
        raise ValueError("Semantic exporter gene order mismatch")
    return cases, values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "val", "test", "pool", "train-cases", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    genes = identities(args.pool.read_text().splitlines(), "genes")
    train_cases, reference = load(args.train, genes)
    reference_stats(reference, train_cases, args.train_cases.read_text().splitlines())
    args.out.mkdir(parents=True, exist_ok=False)
    for split, expected in (("val", 447), ("test", 920)):
        cases, raw = load(getattr(args, split), genes)
        if len(cases) != expected or set(cases) & set(train_cases):
            raise ValueError("Semantic evaluation split mismatch")
        np.savez_compressed(args.out / f"{split}.npz", raw=raw, cases=cases, genes=genes,
                            reference=reference, reference_cases=train_cases)


if __name__ == "__main__":
    main()
