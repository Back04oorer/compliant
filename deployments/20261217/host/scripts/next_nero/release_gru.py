"""V3.0 worker-side CPU inference. No CAN or command interface."""
from collections import deque
from hashlib import sha256
import io
from pathlib import Path

import numpy as np
import torch
from torch import nn

WEIGHTS = Path(__file__).resolve().parents[2]/'outputs/nero_release_v3_01/best.pt'
DIGEST = '1095f56173dd7e8a54fa656f844b7fef9f7cdb6e809a70777f1812a8a773bcfb'


class ReleaseNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(56,384), nn.LayerNorm(384), nn.SiLU(),
                                   nn.Linear(384,512), nn.LayerNorm(512))
        self.gru = nn.GRU(512,512,4,batch_first=True,dropout=.08)
        self.head = nn.Sequential(nn.LayerNorm(512), nn.Linear(512,256), nn.SiLU(), nn.Linear(256,2))

    def forward(self, x, hidden=None):
        h, hidden = self.gru(self.embed(x), hidden)
        return self.head(h), hidden


class LoadObserver:
    def __init__(self, path=WEIGHTS, digest=DIGEST):
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError('GRU 权重校验失败')
        data = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
        self.net = ReleaseNet().eval()
        self.net.load_state_dict(data['model'], strict=True)
        self.history = deque(maxlen=31)
        self.reset()

    def reset(self):
        self.neutral = None
        self.history.clear()
        self.hidden = self.target = self.stamp = self.reference = None

    @torch.inference_mode()
    def update(self, stamp, values):
        q, _, cmd, tau = values[:4]
        if not np.isfinite(values[:4]).all():
            self.reset()
            raise ValueError('V3.0 GRU 输入无效')
        if (self.stamp is None or stamp - self.stamp != 10_000_000
                or np.max(np.abs(cmd-self.target)) > .001):
            self.reset()
            self.target = cmd.copy()
            self.reference = tau.copy()
        self.stamp = stamp
        self.history.append(q.copy())
        # Same left padding and units as release_model.features on the 5090.
        v2, v10, v30 = ((q-self.history[max(0,len(self.history)-1-n)])*(100/n)
                        for n in (2,10,30))
        neutral = cmd if self.neutral is None else self.neutral
        x = np.concatenate((cmd, np.arcsinh((q-neutral)*200), np.arcsinh(v2*100),
                            np.arcsinh(v10*200), np.arcsinh(v30*200),
                            np.arcsinh((v2-v10)*200), np.arcsinh((v10-v30)*200),
                            np.arcsinh((tau-self.reference)*3)))
        result, self.hidden = self.net(torch.from_numpy(x).float().view(1,1,56), self.hidden)
        if not torch.isfinite(result).all():
            self.reset()
            raise ValueError('V3.0 GRU 输出无效')
        return result[0,0,0].sigmoid().item()
