"""Open-loop replay on recorded J observations. Never publish a command."""
import gzip
import json
import sys
from types import SimpleNamespace

import numpy as np

from sim.piper_fast_grasp.legion_live import LegionStudent
from sim.piper_fast_grasp.continuous_policy import STUDENT


def replay(path):
    ctrl = LegionStudent(STUDENT)
    with gzip.open(path) as data:
        for line in data:
            name, reason, _, rows = json.loads(line)
            ctrl.progress = None
            ctrl.begin()
            deltas = []
            try:
                for r in rows:
                    f = r['feedback']
                    state = SimpleNamespace(q=r['q_in'], qd=r['qd_in'], width=r['width_in'])
                    ctrl.predict(state, np.array(r['pose']))
                    deltas.append(ctrl.delta.copy())
                    packet = dict(f, ack=r['monotonic'], target=r['target'], action_id=r['action_id'])
                    # Preserve the logged target driving the real plant and the reference.
                    ctrl.sensor.consume(packet, r['action_id'], r['target'], r['monotonic'])
                    ctrl.accept()
                # Verify that the last receipt (including the 30.6 ms gap) can feed inference.
                ctrl.predict(state, np.array(r['pose']))
                print(name, reason, len(deltas), 'max command correction mm xyz/jaw',
                      round(np.linalg.norm(np.array(deltas)[:, :3], axis=1).max()*1000, 3),
                      round(np.abs(np.array(deltas)[:, 4]).max()*50, 3))
            finally:
                ctrl.end()


if __name__ == '__main__':
    replay(sys.argv[1])
