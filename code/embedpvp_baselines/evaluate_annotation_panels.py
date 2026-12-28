"""Summarize frozen variant ranks by original causal-gene MP annotation availability."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summarize(rows):
    """Retain missing targets as zero RR/Hits and restrict MR to recoverable cases."""
    present = [row['rank'] for row in rows if row['rank'] is not None]
    assert rows and present
    return {'patients': len(rows), 'recoverable_patients': len(present), 'missing_targets': len(rows) - len(present), 'MR': math.fsum(present) / len(present), 'MRR': math.fsum(1 / rank for rank in present) / len(rows), 'H1': sum(rank <= 1 for rank in present) / len(rows), 'H10': sum(rank <= 10 for rank in present) / len(rows)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    assert config['source_sha256'] == sha(__file__)
    for path, digest in config['hashes'].items():
        assert sha(path) == digest, path
    assert not args.out.exists()
    patients = json.loads(Path(config['patients']).read_text())
    targets = {row['Case'].split('/')[-1].replace('_', ':', 1): row['Gene'] for row in csv.DictReader(Path(config['causal_genes']).open())}
    annotated_genes = {row['Gene'] for row in csv.DictReader(Path(config['original_MP']).open())}
    memberships = []
    for patient in patients:
        present = tuple(patient['causal_key']) in {tuple(v['key']) for v in patient['variants']}
        memberships.append({'case_id': patient['case_id'], 'stratum': patient['stratum'], 'causal_gene': targets[patient['case_id']], 'MP_annotated': targets[patient['case_id']] in annotated_genes, 'recoverable': present})
    assert len(memberships) == 920 and sum(row['MP_annotated'] for row in memberships) == 886
    assert sum(row['recoverable'] for row in memberships) == 904
    assert sum(row['recoverable'] and not row['MP_annotated'] for row in memberships) == 33
    results = []
    for source in config['sources']:
        metrics = json.loads(Path(source['metrics']).read_text())
        assert sha(Path(source['metrics']).parent / 'ranks.tsv') == metrics['ranks_sha256']
        if source['CADD_alone']:
            assert metrics['weight'] == 0 and metrics['rule'] == 'with_CADD'
        with (Path(source['metrics']).parent / 'ranks.tsv').open() as stream:
            records = list(csv.DictReader(stream, delimiter='\t'))
        assert [row['case_id'] for row in records] == [row['case_id'] for row in memberships]
        ranks = []
        for row, member in zip(records, memberships):
            assert row['stratum'] == member['stratum'] and (row['recoverable'] == 'True') == member['recoverable']
            rank = float(row['rank']) if row['rank'] else None
            assert (rank is not None) == member['recoverable']
            assert rank is None or math.isfinite(rank) and rank >= 1
            ranks.append(dict(member, rank=rank))
        panels = {}
        for name, keep in [('all920', lambda row: True), ('MP_annotated886', lambda row: row['MP_annotated']), ('MP_unannotated34', lambda row: not row['MP_annotated'])]:
            if name == 'MP_unannotated34' and not source['capable_without_native_MP']:
                continue
            selected = [row for row in ranks if keep(row)]
            panels[name] = {label: summarize(selected if label == 'all' else [row for row in selected if row['stratum'] == label]) for label in ['all', 'known_gene', 'novel_gene']}
        for label, native_label in [('all', 'all_patients'), ('known_gene', 'known_gene'), ('novel_gene', 'novel_gene')]:
            for current, original in [('MR', 'mr'), ('MRR', 'mrr'), ('H1', 'hits@1'), ('H10', 'hits@10')]:
                assert abs(panels['all920'][label][current] - metrics[native_label]['end_to_end'][original]) < 1e-14
        results.append({'method': source['label'], 'score_variant': source['score_variant'], 'rule': source['rule'], 'weight': metrics['weight'], 'source_metrics': source['metrics'], 'source_metrics_sha256': sha(source['metrics']), 'ranks_sha256': metrics['ranks_sha256'], 'capable_without_native_MP': source['capable_without_native_MP'], 'CADD_alone': source['CADD_alone'], 'panels': panels})
    args.out.mkdir()
    payload = json.dumps(memberships, indent=2) + '\n'
    (args.out / 'membership.json').write_text(payload)
    result = {'config_sha256': sha(args.config), 'source_sha256': sha(__file__), 'membership_sha256': sha(args.out / 'membership.json'), 'annotation_definition': 'Original causal gene has at least one nativeMPannotation; independent of fallback and variant presence', 'no_fitting_or_inference': True, 'TEST_selection': False, 'metric_order': ['MR', 'MRR', 'H1', 'H10'], 'mean_rank_scope': 'recoverable_only', 'agent_model': 'Not exposed in session metadata', 'rows': results}
    (args.out / 'metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    lines = ['# Natural MP annotation panels', '', 'MR is recoverable-only; MRR/Hits retain absent targets as misses. No subgroup fitting, inference or selection. Hits are percentages.', '']
    for panel in ['MP_annotated886', 'MP_unannotated34']:
        lines += ['## ' + panel, '', '| Method | Scores | Rule | N | Recoverable | MR | MRR | H1 (%) | H10 (%) |', '|---|---|---|---:|---:|---:|---:|---:|---:|']
        for row in results:
            if panel not in row['panels']:
                continue
            value = row['panels'][panel]['all']
            lines.append(f"| {row['method']} | {row['score_variant']} | {row['rule']} | {value['patients']} | {value['recoverable_patients']} | {value['MR']:.2f} | {value['MRR']:.4f} | {100*value['H1']:.2f} | {100*value['H10']:.2f} |")
        lines += ['']
    lines += ['Natural annotation absence is not removal of all phenotype information. PFS models may use ontology/background edges and TRAIN-derived disease/gene/phenotype materialized links. Frozen candidate lists, heads and separately VAL-selected fusion weights are unchanged. The unannotated panel is small (34 patients); these are descriptive results. Original native PHIVE/HiPhive replay is separate and not included here.']
    (args.out / 'summary.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({'metrics': str(args.out / 'metrics.json'), 'membership_sha256': result['membership_sha256'], 'rows': len(results)}))


if __name__ == '__main__':
    main()
