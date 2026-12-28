"""Saved VALIDATION evaluation isolated from the continuing training state, for the typed PF pilot.

Adapted from code/clmpt_suite/query/code/evaluate.py (sha256 2d1f3ae2...). Kept: archive/metadata
contract, resume of an already written step, orphan recovery, RNG/sampler/parameter-version invariance,
raw and own-LOO calibrated metrics from one saved matrix, shuffled control, no TEST access.

Changed: scores come from model.profile_scores, which calls the same scorer as training for each encoder;
the archive stores the full candidate score matrix plus the replay payload (shared: joint representation;
and_product: unit branch vectors, per-profile branch counts and branch phenotype IDs, from which every score
is recomputable). The empty control is the shared joint-query path with cosine score for every encoder; it is
descriptive only, not on the AND log-sigmoid scale, and never enters selection (selection reads 'real' only).
"""
import copy
import hashlib
import json
import os
import pathlib
import random
import time

import numpy as np
import torch

from metrics import calibrate, measure
from model import AND_INNER_TEMPERATURE, CANDIDATE_CHUNK, READOUTS, SCORE_SEMANTICS
from state_compare import compare


PROFILE_CHUNK = 32
EMPTY_SEMANTICS = 'descriptive phenotype-free shared-path query, cosine score; not on the AND log-sigmoid scale; never used for selection'


def sha(path):
    digest = hashlib.sha256()
    with pathlib.Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8388608), b''):
            digest.update(block)
    return digest.hexdigest()


def profile_query(hp_ids, relations):
    return {'type': 'profile', 'hp_ids': list(hp_ids), 'constants': {'s' + str(i): h for i, h in enumerate(hp_ids)},
            'atoms': [['s' + str(i), relations['inverse_has_symptom'], 'e1'] for i in range(len(hp_ids))] + [['e1', relations['inverse_associated_with'], 'f']]}


def verify_split(rows, spec, prefix):
    assert len(rows) == spec[prefix + '_cases'], (len(rows), spec[prefix + '_cases'])
    assert sum(len(row['gene_ids']) for row in rows) == spec[prefix + '_associations']


def score_cases(model, rows, bank, should_stop=None):
    """Full score matrix and replay arrays for clinical cases in fixed profile chunks, or None if asked to stop."""
    candidate = torch.tensor(bank['candidate_ids'], device=model.device)
    queries = [profile_query(row['hp_ids'], bank['relations']) for row in rows]
    scores, payload = [], {}
    with torch.no_grad():
        for start in range(0, len(queries), PROFILE_CHUNK):
            if should_stop is not None and should_stop():
                return None
            chunk, extra = model.profile_scores(queries[start:start + PROFILE_CHUNK], candidate)
            scores.append(chunk.cpu().numpy())
            for key, value in extra.items():
                payload.setdefault(key, []).append(value.cpu().numpy())
    arrays = {'validation_real': np.concatenate(scores)}
    if model.encoder == 'shared':
        arrays['validation_representation'] = np.concatenate(payload['representation'])
    else:
        arrays['validation_branch_representation'] = np.concatenate(payload['branch_representation'])
        arrays['validation_branch_counts'] = np.concatenate(payload['branch_counts'])
        arrays['validation_branch_hp_ids'] = np.array([hp for row in rows for hp in row['hp_ids']], dtype=np.int64)
        assert int(arrays['validation_branch_counts'].sum()) == len(arrays['validation_branch_hp_ids']) == len(arrays['validation_branch_representation'])
        assert (arrays['validation_real'] <= 0).all()
    return arrays


def empty_control(model, bank):
    """Phenotype-free query encoded by the shared path for every encoder; cosine score."""
    empty = {'type': 'empty', 'hp_ids': [], 'constants': {}, 'atoms': [['e1', bank['relations']['inverse_associated_with'], 'f']]}
    candidate = torch.tensor(bank['candidate_ids'], device=model.device)
    with torch.no_grad():
        representation = model.encode([empty])
        genes = torch.nn.functional.normalize(model.nbp._entity_embedding(candidate), dim=-1)
        score = torch.nn.functional.normalize(representation, dim=-1) @ genes.T
    return representation.cpu().numpy(), score.cpu().numpy()


def metrics_for(arrays, answers, bank, seen):
    result = {}
    for control, key in (('real', 'validation_real'), ('shuffled', 'validation_shuffled'), ('empty', 'validation_empty')):
        result[control] = {'raw': measure(arrays[key], answers, bank['candidate_ids'], seen_genes=seen)}
        if control != 'empty':
            result[control]['calibrated'] = measure(calibrate(arrays[key]), answers, bank['candidate_ids'], seen_genes=seen)
    result['empty']['semantics'] = EMPTY_SEMANTICS
    return result


def evaluate(model, sampler, bank, spec, output, step, identity_sha256, checkpoint_sha256, should_stop=None):
    output = pathlib.Path(output)
    output.mkdir(exist_ok=True)
    prefix = output / ('fit-step-%06d' % step)
    archive, metadata = prefix.with_suffix('.npz'), prefix.with_suffix('.json')
    if metadata.exists():
        previous = json.loads(metadata.read_text())
        assert previous['identity_sha256'] == identity_sha256 and previous['step'] == step and previous['checkpoint_sha256'] == checkpoint_sha256
        assert sha(archive) == previous['scores_sha256']
        return previous
    for orphan in (archive, archive.with_suffix('.npz.tmp'), metadata.with_suffix('.json.tmp')):
        if orphan.exists():
            recovery = output / 'orphaned'
            recovery.mkdir(exist_ok=True)
            os.replace(orphan, recovery / (str(time.time_ns()) + '-' + orphan.name))
    before = {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state().clone(),
              'cuda': [x.clone() for x in torch.cuda.get_rng_state_all()], 'sampler': copy.deepcopy(sampler.state())}
    was_training = model.training
    versions = [p._version for p in model.parameters()]
    begun = time.time()
    model.eval()
    try:
        rows = bank['validation']
        verify_split(rows, spec, 'validation')
        assert len(bank['candidate_ids']) == spec['candidate_genes'] == len(set(bank['candidate_ids']))
        assert len(bank['validation_shuffle']) == len(rows) and all(0 <= int(i) < len(rows) for i in bank['validation_shuffle'])
        arrays = score_cases(model, rows, bank, should_stop)
        if arrays is None:
            return None
        real = arrays['validation_real']
        empty_representation, empty_score = empty_control(model, bank)
        assert real.shape == (len(rows), len(bank['candidate_ids']))
        assert np.isfinite(real).all() and np.isfinite(empty_score).all()
        arrays.update({'validation_shuffled': real[bank['validation_shuffle']], 'validation_empty': np.repeat(empty_score, len(rows), axis=0),
                       'empty_representation': empty_representation, 'candidate_ids': np.array(bank['candidate_ids']),
                       'score_semantics': np.array(SCORE_SEMANTICS[model.encoder]), 'readout': np.array(READOUTS[model.encoder]),
                       'empty_semantics': np.array(EMPTY_SEMANTICS), 'and_inner_temperature': np.array(AND_INNER_TEMPERATURE),
                       'candidate_chunk': np.array(CANDIDATE_CHUNK), 'profile_chunk': np.array(PROFILE_CHUNK)})
        if should_stop is not None and should_stop():
            return None
        answers = [row['gene_ids'] for row in rows]
        seen = {g for row in bank['training_profiles'] for g in row['answers']}
        metrics = metrics_for(arrays, answers, bank, seen)
        after = {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all(), 'sampler': sampler.state()}
        invariant = compare(before, after)
        assert invariant['exact'] and versions == [p._version for p in model.parameters()]
        if should_stop is not None and should_stop():
            return None
        temporary = archive.with_suffix('.npz.tmp')
        with temporary.open('xb') as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, archive)
        result = {'step': step, 'identity_sha256': identity_sha256, 'checkpoint_sha256': checkpoint_sha256, 'validation': metrics,
                  'encoder': model.encoder, 'readout': READOUTS[model.encoder], 'score_semantics': SCORE_SEMANTICS[model.encoder],
                  'typed_anchors': model.typed_anchors is not None,
                  'counts': {key: spec[key] for key in ('validation_cases', 'validation_associations', 'candidate_genes')},
                  'raw_mrr': metrics['real']['raw']['answer_micro']['mrr'], 'scores_sha256': sha(archive), 'RNG_sampler_unchanged': invariant,
                  'parameter_versions_unchanged': True, 'elapsed_seconds': time.time() - begun,
                  'scope': 'Unfiltered deterministic average-rank metrics on VALIDATION; raw and own-LOO calibrated views from one saved matrix, selected separately; '
                           'empty control is descriptive shared-path cosine only; no TEST.'}
        temporary = metadata.with_suffix('.json.tmp')
        with temporary.open('x') as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, metadata)
        return result
    finally:
        random.setstate(before['python'])
        np.random.set_state(before['numpy'])
        torch.set_rng_state(before['torch'])
        torch.cuda.set_rng_state_all(before['cuda'])
        model.train(was_training)
