"""Read only finalized TopCam MCAP logs. Output numeric trial records, no ROS node."""
import hashlib
import json
from pathlib import Path
import sys

import rosbag2_py
from rclpy.serialization import deserialize_message
from std_msgs.msg import String


def extract(root):
    for name, folder in [('student', 'topcam_fp_student_20261214_100hz'),
                         ('centered', 'topcam_fp_center_20x30_02_100hz')]:
        for meta in sorted((root/folder/'runs/student_topcam').glob('*/metadata.yaml')):
            src = meta.parent
            reader = rosbag2_py.SequentialReader()
            reader.open(rosbag2_py.StorageOptions(uri=str(src), storage_id='mcap'),
                        rosbag2_py.ConverterOptions('', ''))
            trial = 0
            source = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in src.glob('*.mcap')}
            while reader.has_next():
                topic, raw, _ = reader.read_next()
                if topic != '/right/student/trial':
                    continue
                msg = json.loads(deserialize_message(raw, String).data)
                if msg['event'] == 'mit_started':
                    trial += 1
                    yield dict(event='start', group=name, bag=src.name, trial=trial, source=source)
                if msg['event'] == 'target_accepted' and trial:
                    fb = msg['feedback']
                    fields = ('q_in', 'qd_in', 'width_in', 'target', 'feedback_time',
                              'pose', 'action_id', 'monotonic')
                    yield dict({key: msg[key] for key in fields}, event='tick',
                               joint_time=fb['joint_stamp'], q=fb['q'], qd=fb['qd'], width=fb['width'])
            del reader


if __name__ == '__main__':
    for row in extract(Path(sys.argv[1])):
        print(json.dumps(row, separators=(',', ':'), allow_nan=False))
