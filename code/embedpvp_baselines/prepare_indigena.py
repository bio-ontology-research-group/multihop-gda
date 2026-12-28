"""Package the immutable all-case INDIGENA matrix without refitting or ranking."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from evaluate import identities, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saved", type=Path, required=True)
    parser.add_argument("--fold-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cases = identities((args.saved / "cases.txt").read_text().splitlines(), "saved cases")
    genes = identities((args.saved / "indigena/genes.txt").read_text().splitlines(), "saved genes")
    index = {case: number for number, case in enumerate(cases)}
    scores = np.load(args.saved / "indigena/scores.npy", mmap_mode="r", allow_pickle=False)
    if scores.shape != (len(cases), len(genes)):
        raise ValueError("Saved matrix identity mismatch")
    splits = {}
    for split, count in (("train", 2450), ("val", 447), ("test", 920)):
        with (args.fold_dir / f"{split}.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        names = identities([row["Case"] for row in rows], split)
        if len(names) != count or set(names) - set(index):
            raise ValueError("Frozen split mismatch")
        splits[split] = names
    all_names = sum(splits.values(), [])
    if len(set(all_names)) != len(cases) or set(all_names) != set(cases):
        raise ValueError("Frozen splits do not partition saved cases")
    reference = scores[[index[case] for case in splits["train"]]]
    if not np.isfinite(reference).all():
        raise ValueError("Incomplete TRAIN reference scores")
    args.out.mkdir(parents=True, exist_ok=False)
    for split in ("val", "test"):
        raw = scores[[index[case] for case in splits[split]]]
        valid = np.isfinite(raw).all(axis=1)
        if np.any(np.isfinite(raw).any(axis=1) != valid):
            raise ValueError("Partially missing case score row")
        np.savez_compressed(args.out / f"{split}.npz", raw=raw, cases=splits[split], genes=genes,
                            reference=reference, reference_cases=splits["train"], valid_profiles=valid)
    (args.out / "train-cases.txt").write_text("\n".join(splits["train"]) + "\n")
    report = dict(source_sha256=sha256(args.saved / "indigena/scores.npy"),
                  cases_sha256=sha256(args.saved / "cases.txt"),
                  genes_sha256=sha256(args.saved / "indigena/genes.txt"),
                  inference_run=False, metrics_computed=False,
                  selection="Historical TEST-stage TRAIN-only retrain, best validation epoch290; not original sweep epoch210",
                  artifacts={split: sha256(args.out / f"{split}.npz") for split in ("val", "test")})
    (args.out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
