"""Extract only accepted observations from finalized MCAP files. No ROS node or live input."""
import json
from pathlib import Path
import sys

import rosbag2_py
from rclpy.serialization import deserialize_message
from std_msgs.msg import String


def extract(folder):
    for path in sorted(folder.glob('*/metadata.yaml')):
        reader = rosbag2_py.SequentialReader()
        reader.open(rosbag2_py.StorageOptions(uri=str(path.parent), storage_id='mcap'),
                    rosbag2_py.ConverterOptions('', ''))
        active = False
        while reader.has_next():
            topic, data, _ = reader.read_next()
            if topic != '/right/student/trial':
                continue
            entry = json.loads(deserialize_message(data, String).data)
            if entry['event'] == 'mit_started':
                active = True
                yield dict(event='start', case=path.parent.name)
            elif active and entry['event'] == 'target_accepted':
                fb = entry['feedback']
                row = {key:entry[key] for key in ('q_in', 'qd_in', 'width_in', 'target', 'feedback_time', 'pose')}
                # The bridge samples again before publishing. Keep its q, qd and joint
                # timestamp together rather than borrowing a stamp from a later read.
                yield dict(row, event='tick', joint_time=fb.get('joint_stamp'), q=fb['q'],
                           qd=fb['qd'], width=fb['width'])
        del reader


if __name__ == '__main__':
    for entry in extract(Path(sys.argv[1])):
        print(json.dumps(entry, separators=(',', ':'), allow_nan=False))
