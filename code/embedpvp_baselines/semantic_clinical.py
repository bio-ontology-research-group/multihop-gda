"""Export one frozen clinical semantic score matrix without ranking or selection."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            value.update(block)
    return value.hexdigest()


def write(path, value):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def load(path, genes, cases):
    rows = [line.split('\t') for line in path.read_text().splitlines()]
    if len(rows) != len(cases) or {row[1] for row in rows} != set(cases):
        raise ValueError('Case coverage differs')
    if any(len(row) != 3 + len(genes) for row in rows):
        raise ValueError('Score shape differs')
    if Path(str(path) + '.candidates.txt').read_text().splitlines() != genes:
        raise ValueError('Candidate order differs')
    by_case = {row[1]: [float(value) for value in row[3:]] for row in rows}
    values = np.asarray([by_case[case] for case in cases], dtype=np.float64)
    if values.shape != (len(cases), len(genes)) or not np.isfinite(values).all():
        raise ValueError('Invalid score values')
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--approval', required=True, type=Path)
    parser.add_argument('--method', required=True, choices=['Resnik-BMA', 'Lin-BMA', 'SimGIC'])
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    begun = time.monotonic()
    config = json.loads(args.config.read_text())
    approval = json.loads(args.approval.read_text())
    identity = dict(config_sha256=sha(args.config), source_sha256=sha(Path(__file__)), method=args.method)
    if approval.get('root_GO') is not True or any(approval.get(key) != identity[key] for key in ('config_sha256', 'source_sha256')):
        raise ValueError('Exact source/config GO required')
    if config['split'] not in ('val', 'test') or config['chunk_size'] != 256 or config['max_seconds'] != 9600:
        raise ValueError('Unexpected frozen execution scope')
    if config.get('runtime_files_pending', True) or not config['runtime_files'] or np.__version__ != config['numpy_version']:
        raise ValueError('Frozen runtime fingerprint required')
    for item in list(config['inputs'].values()) + config['runtime_files']:
        if sha(item['path']) != item['sha256']:
            raise ValueError('Input/runtime identity changed: ' + item['path'])
    gate = config['TRAIN_first16_gates'][args.method]
    if sha(gate['path']) != gate['sha256'] or json.loads(Path(gate['path']).read_text())['pilot_overlap_exact'] is not True:
        raise ValueError('Qualified TRAIN first16 gate required')
    method = config['methods'][args.method]
    if sha(method['source']) != method['source_sha256']:
        raise ValueError('Semantic source changed')
    paths = {key: Path(item['path']) for key, item in config['inputs'].items()}
    cases = paths['cases'].read_text().splitlines()
    genes = paths['genes'].read_text().splitlines()
    count = {'val': 447, 'test': 920}[config['split']]
    if len(cases) != count or len(set(cases)) != count or cases != sorted(cases):
        raise ValueError('Frozen clinical cases differ')
    if len(genes) != 784 or len(set(genes)) != 784:
        raise ValueError('Expected784annotated candidate genes')
    with paths['profiles'].open() as stream:
        profiles = list(csv.DictReader(stream))
    if {row['Case'] for row in profiles} != set(cases):
        raise ValueError('Profiles must contain exactly selected clinical cases')
    if args.resume:
        if json.loads((args.out / 'identity.json').read_text()) != identity:
            raise ValueError('Resume identity differs')
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        write(args.out / 'identity.json', identity)
        write(args.out / 'progress.json', dict(identity=identity, completed_cases=0, total_cases=count))
    if (args.out / 'COMPLETE.json').exists():
        raise ValueError('Completed reference is immutable')
    reference = np.empty((count, 784), dtype=np.float64)
    env = dict(os.environ)
    for key in ('CLASSPATH', 'GROOVY_HOME', 'GROOVY_CONF', 'GROOVY_OPTS', 'JAVA_TOOL_OPTIONS', 'JDK_JAVA_OPTIONS', '_JAVA_OPTIONS', 'JAVA_OPTS', 'JAVACMD', 'GROOVY_PREVIEW_FEATURES', 'GROOVY_TURN_OFF_JAVA_WARNINGS'):
        env.pop(key, None)
    groovy_home = str(Path(config['groovy']).parent.parent)
    env.update(JAVA_HOME=config['java_home'], JAVA_OPTS=config['java_opts'], GROOVY_HOME=groovy_home, GROOVY_CONF=groovy_home + '/conf/groovy-starter.conf', JAVACMD=config['java_home'] + '/bin/java')
    for begin in range(0, count, 256):
        end = min(begin + 256, count)
        chunk_cases = cases[begin:end]
        stage = args.out / f'chunk-{begin:04d}-{end:04d}'
        output = stage / 'baseline_results' / (method['stem'] + '_fold0_pool_' + sha(paths['genes'])[:12] + '_results.txt')
        receipt = stage / 'COMPLETE.json'
        if receipt.exists():
            saved = json.loads(receipt.read_text())
            if saved['identity'] != identity or saved['output_sha256'] != sha(output):
                raise ValueError('Completed chunk identity differs')
            reference[begin:end] = load(output, genes, chunk_cases)
            continue
        if time.monotonic() - begun >= config['max_seconds']:
            raise SystemExit(75)
        if stage.exists():
            if not args.resume:
                raise ValueError('Unowned chunk appeared')
            for previous in range(1, 10000):
                abandoned = stage.with_name(stage.name + f'-incomplete-{previous}')
                if not abandoned.exists():
                    stage.rename(abandoned)
                    break
            else:
                raise ValueError('Too many incomplete attempts')
        stage.mkdir()
        for source, target in (('ontology', 'upheno.owl'), ('genes', 'candidates.txt'), ('annotations', 'gene_phenotypes.csv')):
            (stage / target).symlink_to(paths[source])
        (stage / 'gene_diseases.csv').write_text('Gene,Disease\n')
        wanted = set(chunk_cases)
        with (stage / 'disease_phenotypes.csv').open('w') as stream:
            writer = csv.writer(stream)
            writer.writerow(['Disease', 'Phenotype'])
            writer.writerows((row['Case'], row['Phenotype']) for row in profiles if row['Case'] in wanted)
        folder = stage / 'folds/fold_0'
        folder.mkdir(parents=True)
        with (folder / 'test.csv').open('w') as stream:
            writer = csv.writer(stream, delimiter='\t')
            writer.writerow(['Gene', 'Disease'])
            writer.writerows((genes[0], case) for case in chunk_cases)
        command = ['timeout', '--signal=TERM', '--kill-after=15s', '600s', config['groovy'], method['source'], '-r', str(stage.resolve()), '-ic', 'resnik', '-fold', '0', '-c', str((stage / 'candidates.txt').resolve())] + method['flags']
        write(stage / 'COMMAND.json', dict(identity=identity, command=command, JAVA_HOME=env['JAVA_HOME'], JAVA_OPTS=env['JAVA_OPTS'], cases=chunk_cases))
        chunk_started = time.monotonic()
        with (stage / 'stdout.log').open('x') as stream:
            result = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode != 0:
            write(stage / 'FAILED.json', dict(returncode=result.returncode, seconds=time.monotonic() - chunk_started))
            raise SystemExit(result.returncode)
        values = load(output, genes, chunk_cases)
        reference[begin:end] = values
        write(receipt, dict(identity=identity, output_sha256=sha(output), cases=len(chunk_cases), genes=784, seconds=time.monotonic() - chunk_started, TRAIN_first16_gate_previously_verified=True))
        write(args.out / 'progress.json', dict(identity=identity, completed_cases=end, total_cases=count))
        print(json.dumps(dict(method=args.method, completed_cases=end, seconds=time.monotonic() - begun)), flush=True)
    if not np.isfinite(reference).all():
        raise ValueError('Nonfinite reference')
    if (args.out / 'scores.npz').exists():
        (args.out / 'scores.npz').rename(args.out / ('scores-incomplete-' + str(time.time_ns()) + '.npz'))
    np.savez_compressed(args.out / 'scores.npz', raw=reference, cases=cases, genes=genes)
    write(args.out / 'COMPLETE.json', dict(identity=identity, scores_sha256=sha(args.out / 'scores.npz'), cases=count, genes=784, split=config['split'], metrics_computed=False, seconds=time.monotonic() - begun))


if __name__ == '__main__':
    main()
