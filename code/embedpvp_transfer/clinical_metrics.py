"""Suite-compatible clinical metrics using the common keep-all ranking implementation."""
import numpy as np
from common_evaluate import rank_cases


def aggregate(ranks):
    values = np.asarray(ranks, dtype=np.float64)
    assert len(values) and np.isfinite(values).all() and np.all(values >= 1)
    return {'hits@1': float(np.mean(values <= 1)), 'hits@10': float(np.mean(values <= 10)), 'mrr': float(np.mean(1 / values)), 'mr': float(np.mean(values))}


def measure(scores, answers, candidate_ids, filtered=False, seen_genes=None):
    assert not filtered, 'Clinical primary evaluator is unfiltered'
    assert np.isfinite(scores).all() and len(scores) == len(answers)
    pool = list(map(str, candidate_ids))
    ranks, per_query, seen, records = [], [], [], []
    for index, (values, genes) in enumerate(zip(scores, answers)):
        row_ranks = []
        for gene in genes:
            case = str(index)
            record = rank_cases(np.asarray(values)[None, :], [case], pool, {case: str(gene)}, pool)[0]
            rank = record['rank']
            row_ranks.append(rank)
            records.append(record)
            if seen_genes is not None:
                seen.append(gene in seen_genes)
        ranks.extend(row_ranks)
        per_query.append(aggregate(row_ranks))
    result = {'queries': len(answers), 'associations': len(ranks), 'answer_micro': aggregate(ranks), 'query_macro': {key: float(np.mean([row[key] for row in per_query])) for key in ('hits@1', 'hits@10', 'mrr', 'mr')}, 'ranks': ranks, 'imputed_targets': sum(row['imputed'] for row in records), 'absent_target_policy': 'expected_rank_(pool_size+1)/2_keepall'}
    if seen_genes is not None:
        seen = np.asarray(seen, dtype=bool)
        ranks = np.asarray(ranks)
        for label, mask in [('TRAIN_seen_target_gene', seen), ('TRAIN_unseen_target_gene', ~seen)]:
            result[label] = {'associations': int(mask.sum()), **aggregate(ranks[mask])} if mask.any() else {'associations': 0}
    return result
