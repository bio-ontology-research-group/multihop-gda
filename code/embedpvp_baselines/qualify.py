"""Inventory immutable baseline inputs without inference or metric computation."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate import sha256


def describe(path):
    path = Path(path)
    if not path.is_file():
        return dict(path=str(path), exists=False)
    return dict(path=str(path), exists=True, bytes=path.stat().st_size, sha256=sha256(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    git = Path.home() / "Git/embedpvp2"
    current = Path.home() / "projects/embedpvp2"
    base = Path(__file__).resolve().parents[2]
    files = [git / "data/gda/results/embeddings/test_indigena_owl2vecstar_d100_lr0.001_bs2048_embeddings.tsv",
             git / "data/gda/gene_phenotypes_mp.csv", git / "data/gda/upheno.owl",
             git / "code/gda/kge_transd.py", git / "code/eval/indigena_pheno_scores.py",
             git / "data/split/case_phenotypes.csv",
             current / "code/eval/ultra_pheno_scores.py",
             current / "code/eval/phenoquery_pheno_scores.py",
             current / "data/ultra/ultra_4g.pth",
             base / "code/baselines/semantic_similarity.groovy",
             base / "code/baselines/semantic_similarity_simgic.groovy"]
    files += [git / f"data/split/folds/fold_0/{split}.csv" for split in ("train", "val", "test")]
    saved = current / "results/gene_split_comparison_20261115"
    files += [saved / name for name in ("cases.txt", "indigena/genes.txt", "indigena/scores.npy", "independent-verification.json")]
    arrays = []
    matrix = np.load(saved / "indigena/scores.npy", mmap_mode="r", allow_pickle=False)
    cases = (saved / "cases.txt").read_text().splitlines()
    genes = (saved / "indigena/genes.txt").read_text().splitlines()
    arrays.append(dict(method="INDIGENA", shape=list(matrix.shape), cases=len(cases), genes=len(genes),
                       unique_cases=len(set(cases)), unique_genes=len(set(genes)),
                       shape_matches=matrix.shape == (len(cases), len(genes))))
    caches = []
    for family in ("ultra_cadd_20261025", "phenoquery_typed_ultraquery_and_cadd_20261102"):
        for split in ("val", "test"):
            folder = current / f"results/{family}/pheno_{split}"
            for name in ("manifest.json", "scores.npz", "reference_cases.txt", "reference_scores.npy"):
                files.append(folder / name)
            meta = json.loads((folder / "manifest.json").read_text())
            with np.load(folder / "scores.npz", allow_pickle=False) as archive:
                caches.append(dict(method=family, split=split, genes=len(archive["genes"]),
                                   cases=len(archive["cases"]), raw_shape=list(archive["raw"].shape),
                                   checkpoint_sha256=meta.get("checkpoint_sha256", meta.get("parent_manifest", {}).get("checkpoint_sha256")),
                                   full_diagnostic_pool_coverage=False))
    report = dict(files=[describe(path) for path in files], array_metadata=arrays, caches=caches,
                  inference_run=False, metrics_computed=False,
                  scope="Read-only file identity and array shape qualification; no score-based method choice")
    with args.out.open("x") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
