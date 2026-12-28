"""Qualify candidate-domain expansion against retained VAL score overlap."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate import identities, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("existing", "expanded", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--atol", type=float, required=True)
    parser.add_argument("--rtol", type=float, required=True)
    args = parser.parse_args()
    if not np.isfinite([args.atol, args.rtol]).all() or min(args.atol, args.rtol) < 0:
        raise ValueError("Finite nonnegative declared tolerances required")
    with np.load(args.existing, allow_pickle=False) as old, np.load(args.expanded, allow_pickle=False) as new:
        old_cases = identities(old["cases"], "existing cases")
        new_cases = identities(new["cases"], "expanded cases")
        old_genes = identities(old["genes"], "existing genes")
        new_genes = identities(new["genes"], "expanded genes")
        cases = {case: number for number, case in enumerate(new_cases)}
        genes = {gene: number for number, gene in enumerate(new_genes)}
        if set(old_cases) - set(cases) or set(old_genes) - set(genes):
            raise ValueError("Expanded export does not cover existing identities")
        checks = {}
        for key in ("raw", "calibrated"):
            a = old[key]
            b = new[key][[cases[case] for case in old_cases]][:, [genes[gene] for gene in old_genes]]
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError("Nonfinite overlap scores")
            checks[key] = dict(passed=bool(np.allclose(a, b, atol=args.atol, rtol=args.rtol)),
                               exact=bool(np.array_equal(a, b)), cells=a.size,
                               max_absolute_difference=float(np.max(np.abs(a - b))))
    report = dict(passed=all(value["passed"] for value in checks.values()), checks=checks,
                  atol=args.atol, rtol=args.rtol, existing_sha256=sha256(args.existing),
                  expanded_sha256=sha256(args.expanded), metrics_computed=False)
    with args.out.open("x") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    if not report["passed"]:
        raise SystemExit("VAL overlap qualification failed")


if __name__ == "__main__":
    main()
