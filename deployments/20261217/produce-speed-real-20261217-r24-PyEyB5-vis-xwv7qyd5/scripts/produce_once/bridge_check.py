"""Replay MuJoCo feedback through J's real validators with an in-memory publisher."""
import json
import os
import sys
import time

from student_feedback import Feedback
from student_policy_bridge import PolicyJS
from student_right_bridge import validate


def replay(rows):
    def read():
        now = time.monotonic()
        return Feedback(row['q_in'], row['qd_in'], row['width_in'], 0., True, now, joint_stamp=now)

    def publish(target, observed_at, feedback, **options):
        assert options['mode'] == 'direct_mit'
        validate(target, observed_at, feedback, timed=True, change_mode=True, direct_mit=True)

    row = rows[0]
    policy = PolicyJS(read, publish, None, lambda *a, **kw: time.monotonic())
    policy.enter('mit_sysid_121443_v5', 200, 'run')
    assert policy.fast_close and abs(policy.jaw_step - 0.0008) < 1e-12
    for row in rows:
        reply = policy.target(dict(row, image_time=time.monotonic()))
        assert reply['target'] == row['target'] and reply['action_id'] == row['action_id']
    policy.hold('offline')
    print('Mock MIT', row['fruit'], len(rows), 'targets + hold OK')


if __name__ == '__main__':
    os.environ['BRIAN_STUDENT_TOPCAM'] = 'centered'
    with open(sys.argv[1]) as f:
        for rows in json.load(f):
            replay(rows)
