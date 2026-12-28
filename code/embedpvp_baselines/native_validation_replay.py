"""Replay frozen validation score tables through the retained native combination engine."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    root = Path(config['output'])
    root.mkdir(exist_ok=True)
    lock = (root / 'active.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    identity = {'config_sha256': sha(args.config), 'source_sha256': sha(__file__)}
    identity_path = root / 'IDENTITY.json'
    if identity_path.exists():
        assert json.loads(identity_path.read_text()) == identity
    else:
        write(identity_path, identity)
    for path, digest in config['hashes'].items():
        assert sha(path) == digest, path
    assert os.statvfs(root).f_bavail * os.statvfs(root).f_frsize >= config['minimum_free_bytes']
    assert int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))) * 1024 >= config['minimum_available_memory_bytes']
    for name in ['JAVA_TOOL_OPTIONS', 'JDK_JAVA_OPTIONS', '_JAVA_OPTIONS', 'CLASSPATH']:
        os.environ.pop(name, None)
    sys.path.insert(0, config['native_source_directory'])
    import run_native_score_tables as scoring
    native = scoring.native
    original_validate = native.validate_output
    original_run_one = native.run_one
    expected = json.loads(Path(config['candidate_pools']).read_text())
    assert config['split'] == 'val' and config['cases'] == 447 and config['total_tasks'] == 10728
    assert len(expected) == config['cases']
    failed = threading.Event()
    progress_lock = threading.Lock()
    state = dict(identity, pid=os.getpid(), started_at=time.time(), completed_this_process=0, total_tasks=config['total_tasks'])
    def validate(task, *values):
        result = original_validate(task, *values)
        rows = native.read_tsv(task['folder'] / (task['safe'] + '.variants.tsv'), native.REQ_VARIANT)
        observed = {(row['CONTIG'].removeprefix('chr'), row['START'], row['REF'], row['ALT']) for row in rows}
        target = {tuple(value) for value in expected[task['case_id']]}
        if observed != target:
            failed.set()
            raise AssertionError(('candidate_identity_mismatch', task['case_id'], task['arm'], len(observed), len(target)))
        return result
    def run_one(task, options, *values):
        if failed.is_set():
            raise RuntimeError('Earlier task failed; no additional native JVM admitted')
        try:
            status = task['folder'] / 'status.json'
            if task['folder'].exists() and any(task['folder'].iterdir()):
                assert status.exists(), ('incomplete_existing_task_preserved', str(task['folder']))
                prior = json.loads(status.read_text())
                assert prior.get('status') == 'validated', ('failed_existing_task_preserved', str(status))
                for name, digest in prior['outputs'].items():
                    assert sha(task['folder'] / name) == digest, name
            assert os.statvfs(root).f_bavail * os.statvfs(root).f_frsize >= config['minimum_free_bytes']
            options.timeout = config['case_timeout_seconds']
            result = original_run_one(task, options, *values)
            assert result['status'] == 'validated', result
            with progress_lock:
                state['completed_this_process'] += 1
                state['updated_at'] = time.time()
                write(root / 'STATE.json', state)
            return result
        except BaseException:
            failed.set()
            raise
    native.validate_output = validate
    native.run_one = run_one
    command = ['native_combination_replay', '--out-dir', str(root), '--jar', config['jar'], '--split', config['split'], '--workers', str(config['workers']), '--java', config['java'], '--app-props', config['properties'], '--base', config['embedpvp_base'], '--vex', config['vex_directory']]
    for model, folder in config['score_runs'].items():
        command += ['--score-run', model + '=' + folder]
    for model, mode in config['score_modes'].items():
        command += ['--score-mode', model + '=' + mode]
    sys.argv = command
    write(root / 'STATE.json', state)
    try:
        scoring.main()
        completion = json.loads((root / 'completion.json').read_text())
        assert completion['complete'] and completion['tasks'] == completion['completed'] == config['total_tasks'] and not completion['failures']
        write(root / 'DONE.json', dict(identity, completed_at=time.time(), total_tasks=config['total_tasks'], candidate_identity_exact=True, metrics_computed=False))
    except BaseException as error:
        write(root / 'ATTENTION.json', dict(identity, at=time.time(), error=repr(error), state=state))
        raise


if __name__ == '__main__':
    main()
