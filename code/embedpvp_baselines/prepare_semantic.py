"""Stage clinical profiles for the paper's unchanged SML semantic scorers."""

import argparse
import csv
import json
from pathlib import Path

from evaluate import identities, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pool", "gene-phenotypes", "case-phenotypes", "ontology", "fold-dir", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    pool = identities(args.pool.read_text().splitlines(), "candidate genes")
    with args.gene_phenotypes.open() as handle:
        gene_rows = list(csv.DictReader(handle))
    annotated = {row["Gene"] for row in gene_rows}
    if set(pool) - annotated:
        raise ValueError("The unchanged SML scripts require annotated candidates")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "upheno.owl").symlink_to(args.ontology.resolve())
    (args.out / "candidates.txt").write_text("\n".join(pool) + "\n")
    with (args.out / "gene_phenotypes.csv").open("w") as handle:
        writer = csv.writer(handle)
        writer.writerows((row["Gene"], row["Phenotype"]) for row in gene_rows)
    with args.case_phenotypes.open() as handle:
        profile_rows = list(csv.DictReader(handle))
    with (args.out / "disease_phenotypes.csv").open("w") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Disease", "Phenotype"])
        writer.writerows((row["Case"], row["Phenotype"]) for row in profile_rows)
    (args.out / "gene_diseases.csv").write_text("Gene,Disease\n")
    mapping = {}
    all_cases = set()
    for number, (split, expected) in enumerate((("train", 2450), ("val", 447), ("test", 920))):
        source = args.fold_dir / f"{split}.csv"
        with source.open() as handle:
            rows = list(csv.DictReader(handle))
        cases = identities([row["Case"] for row in rows], split)
        if len(cases) != expected or all_cases & set(cases):
            raise ValueError("Frozen split sizes or case disjointness mismatch")
        all_cases.update(cases)
        folder = args.out / "folds" / f"fold_{number}"
        folder.mkdir(parents=True)
        with (folder / "test.csv").open("w") as handle:
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(["Gene", "Disease"])
            writer.writerows((pool[0], case) for case in cases)
        mapping[split] = dict(fold=number, cases=len(cases), source_sha256=sha256(source))
    report = dict(splits=mapping, pool_sha256=sha256(args.pool),
                  ontology_sha256=sha256(args.ontology),
                  gene_phenotypes_sha256=sha256(args.gene_phenotypes),
                  case_phenotypes_sha256=sha256(args.case_phenotypes),
                  placeholder_target=pool[0],
                  scope="Placeholder target satisfies unchanged exporter; target index ignored; score each distinct case once. Gene annotations outside the report pool remain in the IC corpus.",
                  inference_run=False)
    (args.out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
