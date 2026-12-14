"""Evaluate two frozen actors on identical held-out poses and a recorded tabletop layout."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from . import open_first_ppo
from .run_record import write_json
from .timed_eval import timings


class AuditEnv(open_first_ppo.OpenFirstEnv):
    def reset(self, **kwargs):
        self.samples = []
        return super().reset(**kwargs)

    def _contacts(self):
        grip, supported, load = super()._contacts()
        center = self.data.body(self.box_body).xpos.copy()
        axes = self.data.site_xmat[self.tip].reshape(3, 3)
        relative = axes.T @ (center - self.data.site_xpos[self.tip])
        self.samples.append((self.data.time - self.start_time, grip and not supported, center, relative))
        return grip, supported, load


def init_audit():
    open_first_ppo.env = AuditEnv()


def evaluate(job):
    row = open_first_ppo.rollout(job)
    row.update(timings(open_first_ppo.env))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('layout', type=Path, help='JSON with box_xy_yaw in base-frame meters and radians')
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    config = json.loads((args.run / 'config.json').read_text())
    layout = json.loads(args.layout.read_text())['box_xy_yaw']
    with ProcessPoolExecutor(args.workers, initializer=init_audit) as pool:
        for name, path in [('old', Path(config['parent'])), ('candidate', args.run / 'student.pt')]:
            jobs = [(seed, path, None, None, None, None) for seed in config['heldout']]
            for mm in [0, 10, -10]:
                trace = args.run / f'recent_{name}_{mm}mm.npz'
                jobs.append((123000, path, layout, [0., .001 * mm], None, trace))
            write_json(args.run / f'{name}_audit.json', list(pool.map(evaluate, jobs)))


if __name__ == '__main__':
    main()
