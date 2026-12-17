"""Offline sensitivity check using recorded object estimates as approximate placements."""
import argparse
import json
from pathlib import Path

import numpy as np
from audit import BASE, episode
from sim.piper_fast_grasp.mit_student import digest


def compare(root,fit,models):
    out = []
    for i,sample in enumerate(fit):
        if sample['group']!='P':
            continue
        # The real box pose is unknown. Project the first camera estimate onto
        # the tabletop with its measured yaw. This is not a recorded outcome.
        pose = sample['pose']
        w,x,y,z = pose[3:]
        yaw = float(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
        registration = dict(layout=pose[:2]+[yaw],estimate=pose)
        for path in [None,*models]:
            trace = []
            result = episode(root,620000+i,0,0,0,tick_ms=14,jaw_ms=sample['tau_ms'],delay=1,
                             camera_lag=80,verify=True,candidate=path,registration=registration,
                             cadence=sample,trace=trace)
            assert not result['wait']
            name = path.parent.name+'/'+path.stem if path else 'base'
            print(sample['bag'],name,result.get('request_width_mm'),result['width_at_rise_mm'],
                  result['success'],result['result'])
            out.append(dict(bag=sample['bag'],name=name,digest=digest(path or BASE),trace=trace,
                            recorded_width_mm=sample['width_at_request_mm'],**result))
    return out


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('fit',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('models',nargs='+',type=Path)
    args=cli.parse_args()
    rows=compare(args.root,json.loads(args.fit.read_text()),args.models)
    args.out.write_text(json.dumps(rows,ensure_ascii=False))
