"""Compile QueryProjector with explicit local dependency jars and record their identities."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def digest(path):
    """Return a file's SHA-256 digest."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mowl-lib', type=Path, required=True)
    parser.add_argument('--scala-classpath', required=True,
                        help='OS-path-separated Scala compiler, library and reflect jars')
    parser.add_argument('--output-dir', type=Path, required=True,
                        help='New directory for QueryProjector.jar and JAR_RECEIPT.json')
    args = parser.parse_args()
    compiler = [Path(p).resolve() for p in args.scala_classpath.split(os.pathsep)]
    dependencies = sorted(args.mowl_lib.resolve().glob('*.jar'))
    if not compiler or not all(p.is_file() for p in compiler) or not dependencies:
        parser.error('Provide existing Scala compiler jars and a nonempty mOWL library directory')
    for executable in ('java', 'jar'):
        if shutil.which(executable) is None:
            parser.error(f'{executable} is required on PATH')
    source = Path(__file__).resolve().parent / 'src/main/scala/org/mowl/Projectors/QueryProjector.scala'
    args.output_dir.mkdir(parents=True, exist_ok=False)
    target = args.output_dir / 'QueryProjector.jar'
    with tempfile.TemporaryDirectory(prefix='query-projector-') as temporary:
        command = ['java', '-Dscala.usejavacp=true', '-cp', os.pathsep.join(map(str, compiler)),
                   'scala.tools.nsc.Main', '-classpath', os.pathsep.join(map(str, dependencies)),
                   '-d', temporary, str(source)]
        subprocess.run(command, check=True)
        subprocess.run(['jar', 'cf', str(target.resolve()), '-C', temporary, '.'], check=True)
    receipt = {'source_sha256': digest(source), 'jar_sha256': digest(target),
               'compiler_jars': {str(p): digest(p) for p in compiler},
               'dependency_jars': {str(p): digest(p) for p in dependencies},
               'java_version': subprocess.run(['java', '-version'], capture_output=True,
                                              text=True, check=True).stderr.strip()}
    (args.output_dir / 'JAR_RECEIPT.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(target)


if __name__ == '__main__':
    main()
