"""Unlabelled shadow diagnostics only. The four times are existing controller events."""
import json

import numpy as np
import torch

from .release_model import ReleaseNet, features
from .release_data import OUT

STARTS = [1797322354.157,1797322372.227,1797322392.093,1797322395.743]


@torch.inference_mode()
def replay():
    torch.set_num_threads(2)
    net = ReleaseNet().eval()
    net.load_state_dict(torch.load(OUT/'best.pt',map_location='cpu',weights_only=True)['model'])
    data = np.load(OUT/'legion_161159.npz')
    times = data['stamp_ns']/1e9
    q,c,tau = (torch.from_numpy(data[k]).float() for k in ('q_rad','cmd_rad','motor_nm'))
    rows = []
    for t in STARTS:
        i = int(np.argmin(abs(times-t)))
        # Reconstruct a contiguous, nearly fixed target window ending at each event.
        changed = np.flatnonzero((c[:i]-c[i]).abs().amax(1).numpy()>.001)
        gap = np.flatnonzero(np.diff(times[:i+1])>.011)
        j = max(changed[-1] if len(changed) else -1,gap[-1] if len(gap) else -1)+1
        x = features(q[None,j:i+1],tau[None,j:i+1],c[None,i])
        pred = net(x)[0][0]
        p = pred[-12:,0].sigmoid()
        rows.append(dict(time=t,frames=len(x[0]),score=float(p[-1]),peak120ms=float(p.max()),
                         allow=bool(len(p)==12 and p.max()<.2)))
    print(json.dumps(rows,indent=2))
    (OUT/'shadow.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':
    replay()
