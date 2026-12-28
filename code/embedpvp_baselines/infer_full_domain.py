"""Run unchanged frozen clinical inference with an explicit complete gene domain."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from evaluate import identities, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--domain", type=Path, required=True)
    parser.add_argument("--approval", type=Path, required=True)
    parser.add_argument("upstream_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    approval = json.loads(args.approval.read_text())
    if approval.get("protocol_accepted") is not True or approval.get("root_GO") is not True:
        raise ValueError("Frozen protocol acceptance and coordinator GO required")
    for key, path in (("upstream_sha256", args.upstream), ("domain_sha256", args.domain)):
        if approval.get(key) != sha256(path):
            raise ValueError(f"Approval does not bind {key}")
    argv = args.upstream_args
    if argv and argv[0] == "--":
        argv = argv[1:]
    for option, key in (("--prepared", "prepared_manifest_sha256"), ("--checkpoint", "checkpoint_sha256"), ("--split", "split_sha256")):
        if option not in argv:
            raise ValueError(f"Missing {option}")
        path = Path(argv[argv.index(option) + 1])
        if option == "--prepared":
            path = path / "manifest.json"
        if approval.get(key) != sha256(path):
            raise ValueError(f"Approval does not bind {key}")
    genes = identities(args.domain.read_text().splitlines(), "inference domain")
    prefix = "http://mowl.borg/"
    if any(not gene.startswith(prefix) for gene in genes):
        raise ValueError("Inference domain must contain canonical gene IRIs")
    symbols = {gene[len(prefix):]: "" for gene in genes}
    sys.path.insert(0, str(args.upstream.parent))
    spec = importlib.util.spec_from_file_location("frozen_clinical_driver", args.upstream)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.genes_per_case = lambda unused_directory, membership: {case: dict(symbols) for case in membership}
    sys.argv = [str(args.upstream)] + argv
    module.main()
    out = Path(argv[argv.index("--out-dir") + 1])
    report = dict(wrapper_sha256=sha256(Path(__file__)), upstream_sha256=sha256(args.upstream),
                  domain_sha256=sha256(args.domain), approval_sha256=sha256(args.approval),
                  requested_genes=len(genes),
                  adaptation="Candidate discovery replaced with explicit complete domain; upstream scoring, graph, aggregation and TRAIN references unchanged")
    (out / "domain-adapter.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
