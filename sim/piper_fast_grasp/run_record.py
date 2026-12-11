"""Record the inputs and progress of a Fast Grasp training run."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from time import time


def write_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def write_status(output, phase, steps, **extra):
    write_json(output/'progress.json', dict(phase=phase, steps=steps, updated=time(), **extra))


@contextmanager
def record_run(output, config, checkpoint=None):
    if any((output/name).exists() for name in ('config.json', 'progress.json')):
        raise FileExistsError(f'Training output already exists: {output}')
    source = None
    if checkpoint is not None:
        path = checkpoint.resolve()
        source = dict(path=str(path))
        if path.is_file():
            stat = path.stat()
            source.update(size_bytes=stat.st_size, modified_ns=stat.st_mtime_ns)
    record = dict(started_at=time(), cwd=str(Path.cwd()), command=sys.orig_argv,
                  config=config, source_checkpoint=source)
    with (output/'run.json').open('x') as file:
        json.dump(record, file, indent=2)
        file.write('\n')
    write_status(output, 'starting', 0)
    try:
        yield
    except BaseException as error:
        state = json.loads((output/'progress.json').read_text())
        phase = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed'
        write_status(output, phase, state['steps'])
        raise
