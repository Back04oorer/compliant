"""Select the entry age of the existing descent expert at the first hand-off."""

import numpy as np

from scripts.produce_retry.policy import Recovery

from .policy import features

PARENT = Recovery.pick_throw


def start(matrix, action=None):
    def stream(a, name, params):
        source = PARENT(a, name, params)
        if a.retarget:
            yield from source
            return
        xyz, yaw = a.locked
        x = features(name, xyz[:2], yaw)
        z = x @ matrix if action is None else action
        skip = int(np.rint(np.clip(9 * np.tanh(z[6]), 0, 9)))
        for i, cmd in enumerate(source):
            if i < skip and cmd[0] == "descend":
                continue
            yield cmd

    return stream
