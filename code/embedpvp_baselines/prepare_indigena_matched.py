"""Prepare isolated clinical PFS inputs for the paper INDIGENA training algorithm."""
import argparse
import collections
import csv
import hashlib
import json
import re
from pathlib import Path
import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--graph', type=Path, required=True)
    parser.add_argument('--clinical', type=Path, required=True)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    vocab = json.loads((args.graph / 'vocabulary.json').read_text())
    entities, old_relations = vocab['entities'], vocab['relations']
    old = np.load(args.graph / 'triples.npy', allow_pickle=False)
    forward = sorted(key for key in old_relations if not key.startswith('inverse:'))
    relations = {key: index for index, key in enumerate(sorted(forward + ['http://mowl.borg/causes_phenotype']))}
    relation_map = {value: relations[key] for key, value in old_relations.items() if key in relations}
    keep = np.isin(old[:, 1], list(relation_map))
    triples = old[keep].copy()
    triples[:, 1] = np.asarray([relation_map[int(value)] for value in triples[:, 1]])
    splits = {}
    for split in ('train', 'val', 'test'):
        path = args.clinical / 'folds/fold_0' / (split + '.csv')
        splits[split] = list(csv.DictReader(path.open()))
    heldout = {row['Case'] for split in ('val', 'test') for row in splits[split]}
    assert not heldout.intersection(entities)
    profiles = collections.defaultdict(list)
    for row in csv.DictReader((args.clinical / 'case_phenotypes.csv').open()):
        if row['Phenotype'] in entities:
            profiles[row['Case']].append(row['Phenotype'])
    shortcut = relations['http://mowl.borg/causes_phenotype']
    additions = [(entities[row['Gene']], shortcut, entities[hp]) for row in splits['train'] for hp in profiles[row['Case']]]
    triples = np.unique(np.concatenate([triples, np.asarray(additions, dtype=triples.dtype)]), axis=0)
    np.save(args.out / 'forward-triples.npy', triples, allow_pickle=False)
    (args.out / 'vocabulary.json').write_text(json.dumps({'entities': entities, 'relations': relations}, sort_keys=True) + '\n')
    gp = collections.defaultdict(list)
    for row in csv.DictReader(args.annotations.open()):
        if row['Phenotype'] in entities:
            gp[row['Gene']].append(row['Phenotype'])
    native = sorted(gp)
    pfs = sorted(gene for gene in entities if re.fullmatch(r'http://mowl.borg/[0-9]+', gene))
    (args.out / 'native-phenotype-candidates.json').write_text(json.dumps(native) + '\n')
    (args.out / 'pfs-candidates.json').write_text(json.dumps(pfs) + '\n')
    (args.out / 'gene-phenotypes.json').write_text(json.dumps(gp, sort_keys=True) + '\n')
    for split in ('train', 'val'):
        rows = [{'case_id': row['Case'], 'target_gene': row['Gene'], 'phenotypes': profiles[row['Case']]} for row in sorted(splits[split], key=lambda row: row['Case'])]
        (args.out / (split + '.json')).write_text(json.dumps(rows) + '\n')
    audit = {'TRAIN_associations': len(splits['train']), 'VAL_associations': len(splits['val']), 'TEST_associations_audit_only': len(splits['test']),
             'heldout_clinical_nodes': 0, 'forward_triples': len(triples), 'TRAIN_shortcut_edges': int(np.count_nonzero(triples[:, 1] == shortcut)),
             'native_phenotype_candidates': len(native), 'PFS_candidates': len(pfs),
             'VAL_targets_without_MP': [row['Case'] for row in splits['val'] if row['Gene'] not in gp],
             'shortcut_policy': 'Original INDIGENA paper trainer TRAIN-only gene-causes_phenotype shortcuts; no heldout clinical edges.',
             'selection_domain': 'PENDING_EXPLICIT_DATASET_ADAPTATION_DECISION',
             'sources': {str(path): sha(path) for path in [args.graph / 'triples.npy', args.graph / 'vocabulary.json', args.annotations, args.clinical / 'case_phenotypes.csv']}}
    audit['files'] = {path.name: sha(path) for path in args.out.iterdir() if path.is_file()}
    (args.out / 'AUDIT.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit))


if __name__ == '__main__':
    main()
