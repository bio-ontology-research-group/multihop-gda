"""Audit saved candidate identities and baseline score coverage without metrics."""

import argparse
import collections
import csv
import gzip
import json
from pathlib import Path

from evaluate import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    git = Path.home() / "Git/embedpvp2"
    project = Path.home() / "projects/embedpvp2"
    with (Path.home() / "Git/vexomiser/data/track2_cases.tsv").open() as handle:
        causal = {}
        for row in csv.DictReader(handle, delimiter="\t"):
            causal[row["case_id"]] = ((row.get("chrom_fixed") or "").replace("chr", ""),
                                     str(int(float(row["pos"]))), row["ref"], row["alt"])
    result = dict(splits={}, files=[], metrics_computed=False, scores_used=False)
    all_gene_ids = set()
    for split, directory in (("val", "cadd_phive_val"), ("test", "cadd_filtered")):
        with (git / f"data/split/{split}.tsv").open() as handle:
            cases = [row["case_id"] for row in csv.DictReader(handle, delimiter="\t")]
        variants = {}
        genes_by_case = {}
        source_hash = []
        absent = []
        for case in cases:
            safe = case.replace(":", "_")
            path = git / f"data/exomiser/{directory}/{safe}/{safe}.variants.tsv"
            source_hash.append(dict(case_id=case, path=str(path), sha256=sha256(path)))
            pool = collections.defaultdict(set)
            with path.open() as handle:
                for row in csv.DictReader(handle, delimiter="\t"):
                    key = (row["CONTIG"].replace("chr", ""), row["START"], row["REF"], row["ALT"])
                    if row.get("ENTREZ_GENE_ID"):
                        pool[key].add(row["ENTREZ_GENE_ID"])
                    else:
                        pool[key]
            if not pool:
                raise ValueError(f"Empty pool: {case}")
            variants[case] = dict(pool)
            genes_by_case[case] = set.union(set(), *pool.values())
            all_gene_ids.update(genes_by_case[case])
            if causal[case] not in pool:
                absent.append(case)
        split_result = dict(cases=len(cases), distinct_variants=sum(map(len, variants.values())),
                            candidate_gene_union=len(set.union(set(), *genes_by_case.values())),
                            absent_causal_cases=absent, source_files=source_hash,
                            identity_checks=[], score_coverage=[])
        for family in ("ultra_cadd_20261025", "phenoquery_typed_ultraquery_and_cadd_20261102"):
            archives = list((project / f"results/{family}/full").glob(f"sel_{split}_*raw_candidates.tsv.gz"))
            if len(archives) != 1:
                raise ValueError("Ambiguous candidate archive")
            archive = archives[0]
            retained = collections.defaultdict(dict)
            with gzip.open(archive, "rt") as handle:
                for row in csv.DictReader(handle, delimiter="\t"):
                    key = tuple(row[name] for name in ("chrom", "pos", "ref", "alt"))
                    retained[row["case_id"]][key] = set(json.loads(row["entrez"]))
            if dict(retained) != variants:
                raise ValueError(f"Candidate variant/gene mapping changed: {family}/{split}")
            split_result["identity_checks"].append(dict(method=family, passed=True,
                                                         archive=str(archive), sha256=sha256(archive)))
            for mode in ("raw", "calibrated"):
                table = project / f"results/{family}/pheno_{split}/{mode}.tsv"
                covered = collections.defaultdict(set)
                with table.open() as handle:
                    for row in csv.DictReader(handle, delimiter="\t"):
                        covered[row["case_id"]].add(row["entrez_gene_id"])
                missing = {case: sorted(genes_by_case[case] - covered[case]) for case in cases}
                missing = {case: ids for case, ids in missing.items() if ids}
                split_result["score_coverage"].append(dict(method=family, mode=mode,
                    table=str(table), sha256=sha256(table), missing_case_gene_pairs=sum(map(len, missing.values())),
                    missing_gene_ids=sorted(set.union(set(), *(set(ids) for ids in missing.values()))),
                    cases_with_no_scored_candidate_genes=[case for case in cases if not (genes_by_case[case] & covered[case])]))
        table = git / ("results/pheno/val_indigena_owl2vecstar.tsv" if split == "val" else "results/pheno/indigena_ms_owl2vecstar.tsv")
        covered = collections.defaultdict(set)
        with table.open() as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                covered[row["case_id"]].add(row["entrez_gene_id"])
        missing = {case: genes_by_case[case] - covered[case] for case in cases}
        split_result["score_coverage"].append(dict(method="INDIGENA", mode="raw", table=str(table),
            sha256=sha256(table), missing_case_gene_pairs=sum(map(len, missing.values()))))
        result["splits"][split] = split_result
    result["all_candidate_gene_union"] = len(all_gene_ids)
    result["all_candidate_gene_ids"] = sorted(all_gene_ids)
    for name in ("analysis_cadd.yml", "analysis_cadd_phive.yml"):
        path = Path.home() / "Git/vexomiser/exomiser-data" / name
        result["files"].append(dict(path=str(path), sha256=sha256(path)))
    with args.out.open("x") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
