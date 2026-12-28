"""Deterministically select an identifiable fixed TRAIN panel before model execution."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from compositional_gda.common import canonical_sha, read_json, sha, write_json


def prepare(graph_dir, output):
    graph_dir, output = Path(graph_dir), Path(output)
    if output.exists():
        raise FileExistsError(output)
    complete = read_json(graph_dir / 'COMPLETE.json')
    for name, digest in complete['files'].items():
        if sha(graph_dir / name) != digest:
            raise ValueError('Sanitized source changed: ' + name)
    metadata = read_json(graph_dir / 'metadata.json')
    if canonical_sha(metadata) != complete['identity']:
        raise ValueError('Sanitized source identity changed')
    names = sorted(metadata['training_answers'])
    order = np.random.default_rng(120).permutation(len(names))
    shuffled = [names[int(index)] for index in order]
    used_diseases, used_genes, used_profiles = set(), set(), set()
    pairs, reasons = [], Counter()
    for position, disease in enumerate(shuffled):
        if len(pairs) == 8:
            break
        profile = tuple(sorted(set(metadata['profiles'][disease])))
        genes = set(metadata['training_answers'][disease])
        if disease in used_diseases:
            reasons['already_selected'] += 1
            continue
        if not profile or not genes:
            reasons['empty_profile_or_answers'] += 1
            continue
        if profile in used_profiles or genes & used_genes:
            reasons['profile_or_gene_overlap_with_selected'] += 1
            continue
        partner = None
        for other in shuffled[position + 1:]:
            other_profile = tuple(sorted(set(metadata['profiles'][other])))
            other_genes = set(metadata['training_answers'][other])
            if other in used_diseases or len(other_profile) != len(profile):
                continue
            if (not other_genes or other_profile == profile or other_profile in used_profiles
                    or other_genes & (used_genes | genes)):
                continue
            partner = other
            break
        if partner is None:
            reasons['no_eligible_same_cardinality_partner'] += 1
            continue
        pairs.append([disease, partner])
        for selected in (disease, partner):
            used_diseases.add(selected)
            used_genes.update(metadata['training_answers'][selected])
            used_profiles.add(tuple(sorted(set(metadata['profiles'][selected]))))
    if len(pairs) != 8:
        raise ValueError('The predeclared eight-pair TRAIN panel is infeasible')
    diseases = [d for pair in pairs for d in pair]
    indices = [index ^ 1 for index in range(16)]
    rng = np.random.default_rng(1201)
    training_order = np.concatenate([rng.permutation(16) for _ in range(125)]).tolist()
    inverse_entities = {index: name for name, index in metadata['entities'].items()}
    panel = {'format': 1, 'selection': 'TRAIN-label-constrained seed120 greedy same-arity pairs; globally disjoint complete positives',
             'selection_seed': 120, 'training_order_seed': 1201, 'negative_seed': 0,
             'graph_complete_sha256': sha(graph_dir / 'COMPLETE.json'),
             'source_sha256': sha(__file__), 'diseases': diseases, 'pairs': pairs,
             'swap_indices': indices, 'training_order': training_order,
             'rejection_counts': dict(reasons), 'eligible_source_diseases': len(names),
             'profiles': {d: metadata['profiles'][d] for d in diseases},
             'phenotype_names': {d: [inverse_entities[p] for p in metadata['profiles'][d]] for d in diseases},
             'answers': {d: metadata['training_answers'][d] for d in diseases},
             'pair_counts': [{'phenotypes': len(metadata['profiles'][pair[0]]),
                              'answers': [len(metadata['training_answers'][d]) for d in pair]} for pair in pairs],
             'presentations_per_patient': np.bincount(training_order, minlength=16).tolist(),
             'controls': 'within-pair actual-profile swap preserving each unique-HP count; one empty raw prior'}
    write_json(output, panel)
    print({'panel_sha256': sha(output), 'patients': len(diseases), 'complete_positive_genes': len(used_genes),
           'phenotype_counts': [len(panel['profiles'][d]) for d in diseases], 'presentations': panel['presentations_per_patient']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--graph-dir', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    prepare(args.graph_dir, args.output)
