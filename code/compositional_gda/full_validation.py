"""Validation-only strict and relaxed panel ranking for the full pair-bank study."""
import numpy as np


def metrics(values):
    values = np.asarray(values, dtype=np.float64)
    return {'hits@10': float(np.mean(values <= 10)), 'hits@1': float(np.mean(values <= 1)),
            'mrr': float(np.mean(1 / values)), 'mr': float(np.mean(values)) if np.isfinite(values).all() else 'Infinity'}


def calibrate(scores):
    shifted = scores.astype(np.float64) - scores[:1]
    n = len(shifted) - 1
    mean = (shifted.sum(0) - shifted) / n
    variance = (shifted * shifted).sum(0) / n - shifted * shifted / n - mean * mean
    return (shifted - mean) / (np.sqrt(np.maximum(variance, 0)) + 1e-12)


def evaluate_panel(path, metadata, step):
    candidates = {gene: i for i, gene in enumerate(metadata['candidate_ids'])}
    readouts = {}
    with np.load(path, allow_pickle=False) as archive:
        for mode in ('bma', 'gene', 'shared'):
            raw = archive['panel__' + mode + '__raw'].astype(np.float64)
            empty = archive['panel__' + mode + '__empty']
            strict = raw.copy()
            strict[empty] = 0
            tables = {'strict_raw': strict, 'strict_calibrated': calibrate(strict),
                      'relaxed_raw': raw, 'relaxed_calibrated': calibrate(raw)}
            result = {}
            for key, matrix in tables.items():
                matrix = matrix.copy()
                is_strict = key.startswith('strict_')
                if is_strict:
                    matrix[empty] = 0
                ranks = []
                for row, record in enumerate(metadata['panel']):
                    for gene in record['association_answers']:
                        score = matrix[row, candidates[gene]]
                        rank = 1 + (matrix[row] > score).sum() + ((matrix[row] == score).sum() - 1) / 2
                        ranks.append(np.inf if is_strict and empty[row] else rank)
                result[key] = metrics(ranks)
            result['empty_fraction'] = float(np.mean(empty))
            readouts[mode] = result
    return {'step': step, 'validation': str(path), 'readouts': readouts}
