"""Evaluate complete gene score matrices under the frozen clinical protocol."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def identities(values, name):
    result = [str(value) for value in values]
    if not result or len(result) != len(set(result)) or any(not value for value in result):
        raise ValueError(f"Invalid or duplicate {name}")
    return result


def reference_stats(reference, reference_cases, expected_train_cases):
    """Fit each gene on all distinct TRAIN cases with equal case weight."""
    names = identities(reference_cases, "reference cases")
    expected = identities(expected_train_cases, "TRAIN cases")
    if len(expected) != 2450 or set(names) != set(expected):
        raise ValueError("Reference must contain exactly the frozen 2450 TRAIN cases")
    values = np.asarray(reference, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != len(names) or not np.isfinite(values).all():
        raise ValueError("TRAIN references must be complete finite case-by-gene scores")
    return values.mean(axis=0), values.std(axis=0, ddof=0)


def calibrate(raw, mean, std):
    """Apply fixed-TRAIN population standardization with epsilon 1e-12."""
    raw = np.asarray(raw, dtype=np.float64)
    mean, std = np.asarray(mean, dtype=np.float64), np.asarray(std, dtype=np.float64)
    if raw.ndim != 2 or mean.shape != (raw.shape[1],) or std.shape != mean.shape:
        raise ValueError("Calibration moments must match exact gene dimension")
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std < 0):
        raise ValueError("Calibration moments must be finite with nonnegative SD")
    return (raw - mean) / (std + 1e-12)


def rank_cases(scores, cases, genes, targets, pool, valid_profiles=None):
    """Retain all cases; impute absent target/profile at (pool size + 1)/2."""
    cases = identities(cases, "cases")
    genes = identities(genes, "score genes")
    pool = identities(pool, "report pool")
    values = np.asarray(scores)
    if values.shape != (len(cases), len(genes)):
        raise ValueError("Score shape does not match identities")
    if set(cases) != set(targets):
        raise ValueError("Score cases must exactly equal frozen evaluation cases")
    columns = {gene: index for index, gene in enumerate(genes)}
    missing = set(pool) - set(columns)
    if missing:
        raise ValueError(f"Incomplete pool coverage: {len(missing)} genes")
    selected = values[:, [columns[gene] for gene in pool]]
    pool_index = {gene: index for index, gene in enumerate(pool)}
    if valid_profiles is None:
        valid_profiles = {case: True for case in cases}
    if set(valid_profiles) != set(cases):
        raise ValueError("Profile validity must cover every evaluation case")
    records = []
    for case, row in zip(cases, selected):
        target = targets[case]
        if valid_profiles[case] and not np.isfinite(row).all():
            raise ValueError(f"Nonfinite scores for represented profile: {case}")
        reason = "absent_target" if target not in pool_index else ""
        if not valid_profiles[case]:
            reason = "absent_profile"
        if reason:
            rank = (len(pool) + 1) / 2
        else:
            score = row[pool_index[target]]
            rank = 1 + int(np.count_nonzero(row > score)) + (int(np.count_nonzero(row == score)) - 1) / 2
        records.append(dict(case_id=case, target_gene=target, rank=rank, imputed=bool(reason), reason=reason))
    return records


def metrics(records, pool_size):
    ranks = np.asarray([record["rank"] for record in records], dtype=np.float64)
    if not len(ranks):
        raise ValueError("No evaluation records")
    return dict(n=len(ranks), candidates=pool_size,
                imputed=sum(record["imputed"] for record in records),
                mean_rank=float(ranks.mean()), median_rank=float(np.median(ranks)),
                mrr=float(np.mean(1 / ranks)),
                **{f"hits@{k}": float(np.mean(ranks <= k)) for k in (1, 3, 10, 100)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--train-cases", type=Path, required=True)
    parser.add_argument("--approval", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    approval = json.loads(args.approval.read_text())
    if approval.get("protocol_accepted") is not True or approval.get("root_GO") is not True:
        raise ValueError("Frozen protocol acceptance and coordinator GO required")
    for key, path in (("bundle_sha256", args.bundle), ("targets_sha256", args.targets),
                      ("pool_sha256", args.pool), ("train_cases_sha256", args.train_cases)):
        if approval.get(key) != sha256(path):
            raise ValueError(f"Approval does not bind {key}")
    with args.targets.open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if len({row["case_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate target case")
    targets = {row["case_id"]: row["target_gene"] for row in rows}
    pool = args.pool.read_text().splitlines()
    train = args.train_cases.read_text().splitlines()
    with np.load(args.bundle, allow_pickle=False) as bundle:
        mean, std = reference_stats(bundle["reference"], bundle["reference_cases"], train)
        cases, genes = bundle["cases"], bundle["genes"]
        if set(map(str, cases)) & set(train):
            raise ValueError("Evaluation and TRAIN identities overlap")
        if bundle["reference"].shape[1] != len(genes):
            raise ValueError("Reference gene columns mismatch")
        if "valid_profiles" in bundle:
            validity_array = bundle["valid_profiles"]
            if validity_array.shape != (len(cases),) or validity_array.dtype != np.dtype(bool):
                raise ValueError("Profile validity must be an exact boolean case vector")
            validity = dict(zip(map(str, cases), map(bool, validity_array)))
        else:
            validity = None
        output = {}
        rank_rows = []
        for mode, scores in (("raw", bundle["raw"]), ("fixedTRAIN", calibrate(bundle["raw"], mean, std))):
            records = rank_cases(scores, cases, genes, targets, pool, validity)
            output[mode] = metrics(records, len(pool))
            rank_rows.extend(dict(mode=mode, **record) for record in records)
        args.out.mkdir(parents=True, exist_ok=False)
        np.savez(args.out / "moments.npz", genes=genes, mean=mean, std=std)
        with (args.out / "ranks.tsv").open("x") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rank_rows[0]), delimiter="\t")
            writer.writeheader()
            writer.writerows(rank_rows)
        output["approval_sha256"] = sha256(args.approval)
        (args.out / "metrics.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
