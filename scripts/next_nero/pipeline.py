"""HDF5, stock NEXT training and rolling inference for a single NERO arm."""
from datetime import datetime
from pathlib import Path
import json

import h5py
import numpy as np
import yaml

from .stream import FIELDS, GAIN, HISTORY, MODE, PERIOD, SCHEMA

KEYS = (*FIELDS, "motor_current_a")
SOURCE = "philiphan0109/factr2_next@0df02c5b26e33911078152b6c587d6e8a160d279"
TRAIN_YAML = Path(__file__).parent/"vendor/factr2_next/config/train.yaml"


def profile(mode, binding):
    if mode != MODE:
        raise ValueError("NEXT 仅支持 MIT")
    return dict(nero_schema=SCHEMA, mode=mode, binding=binding, hz=100, source=SOURCE)


class Recording:
    """Keep only contiguous windows, flush a second at a time; never overwrite files."""

    def __init__(self, path, metadata):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = h5py.File(self.path, "x")
        self.file.attrs.update(metadata, schema="factr2_next_h5_v1", session_name="free_motion",
                               created_at=datetime.now().astimezone().isoformat(), gain=GAIN)
        self.count = self.dropped = 0
        self.pending = []
        self.episode = self.last = None

    def add(self, stamp, values):
        if self.last is not None and stamp-self.last != PERIOD:
            self.pause()
        self.last = stamp
        self.pending.append((stamp, values))
        if len(self.pending) >= 100:
            self._flush()

    def _flush(self):
        if not self.pending:
            return
        if self.episode is None and len(self.pending) < HISTORY:
            self.dropped += len(self.pending)
            self.pending.clear()
            return
        if self.episode is None:
            self.episode = self.file.create_group(f"ep_{len(self.file):04d}")
            for key in KEYS:
                group = self.episode.create_group(key)
                group.create_dataset("data", (0, 7), maxshape=(None, 7), dtype="f4", chunks=(512, 7))
                group.create_dataset("timestamps", (0,), maxshape=(None,), dtype="i8", chunks=(512,))
        stamps, rows = zip(*self.pending)
        rows = np.stack(rows)
        for i, key in enumerate(KEYS):
            for sub, array in (("data", rows[:, i]), ("timestamps", stamps)):
                ds = self.episode[key][sub]
                start = len(ds)
                ds.resize(start+len(stamps), axis=0)
                ds[start:] = array
        self.file.flush()
        self.count += len(stamps)
        self.pending.clear()

    def pause(self):
        self._flush()
        self.episode = self.last = None

    def close(self):
        try:
            self.pause()
            self.file.attrs["complete"] = True
        finally:
            self.file.close()


def inspect_file(path, metadata):
    windows = samples = 0
    with h5py.File(path) as f:
        if not f.attrs.get("complete") or any(f.attrs.get(k) != v for k, v in metadata.items()):
            raise ValueError(f"记录未完成或模式、设备不匹配 {path}")
        if not np.allclose(f.attrs["gain"], GAIN):
            raise ValueError("力矩换算参数不匹配")
        for ep in f.values():
            ts = ep[FIELDS[0]]["timestamps"][:]
            n = len(ts)
            if n < HISTORY or not np.all(np.diff(ts) == PERIOD):
                raise ValueError(f"不连续的采样 {ep.name}")
            for key in KEYS:
                arr = ep[key]["data"][:]
                if (arr.shape != (n, 7) or not np.isfinite(arr).all()
                        or not np.array_equal(ep[key]["timestamps"][:], ts)):
                    raise ValueError(f"数据异常 {ep.name}/{key}")
            if not np.allclose(ep["motor_current_a/data"][:]*GAIN, ep["measured_joint_torque/data"][:],
                               atol=1e-5):
                raise ValueError("电流与力矩不符")
            samples += n
            windows += n-HISTORY+1
    return samples, windows


def train_model(files, output, metadata, epochs, device):
    import torch
    from factr2_next.training import train

    if not files:
        raise ValueError("没有录制数据，请先录制 MIT 无接触轨迹")
    if epochs < 1:
        raise ValueError("训练轮数必须为正")
    sizes = [inspect_file(path, metadata) for path in files]
    n = sum(w for _, w in sizes)
    if n - max(1, int(n * .1)) <= HISTORY:
        raise ValueError("有效连续数据不足，无法分出独立验证集")
    cfg = yaml.safe_load(TRAIN_YAML.read_text())
    cfg["data"].update(train_h5_paths=[str(p.resolve()) for p in files], val_h5_paths=[])
    cfg["nero"] = metadata
    chosen = "cuda" if device == "auto" and torch.cuda.is_available() else device
    if chosen == "auto":
        chosen = "cpu"
    if chosen == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA 不可用，请用 --device cpu")
    # A unique parent avoids collisions between rapid runs and incomplete checkpoints.
    folder = Path(output)/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    cfg["save"].update(output_dir=str(folder), run_name="nero")
    cfg["train"].update(device=chosen, epochs=epochs, batch_size=256)
    print(f"{len(files)} 份记录，{sum(s for s, _ in sizes)/100:.2f} 秒，{n} 个窗口，设备 {chosen}")
    train.set_seed(cfg["train"]["seed"])
    tr, val = train.make_datasets(cfg["data"], None)
    x, y = train.dataset_arrays(tr)
    if np.any(np.ptp(x[:, -1, :7], axis=0) < 1e-5) or np.any(np.ptp(y, axis=0) < 1e-6):
        raise ValueError("训练段存在角度或力矩不变化的轴，请检查七轴信号并补录多姿态数据")
    # Save validation inputs before the stock trainer normalizes its own dataset.
    vx, vy = train.dataset_arrays(val)
    del tr, val, x, y
    train.train_arm(cfg, None)
    run = next(folder.glob("nero_single_*"))
    loaded = load_model(run, metadata)
    norm = loaded.normalization
    with torch.inference_mode():
        tx = torch.from_numpy((vx-norm["x_mean"])/norm["x_std"])
        predicted = torch.cat([loaded.model(b) for b in tx.split(128)]).numpy()
    mae = np.abs(predicted*norm["y_std"]+norm["y_mean"]-vy).mean(axis=0)
    if not np.isfinite(mae).all():
        raise ValueError("模型产生非有限值，取消发布")
    result = dict(validation_windows=len(vy), free_motion_mae_nm=mae.tolist())
    (run/"validation.json").write_text(json.dumps(result, indent=2))
    print("无接触留出段各轴平均绝对误差 (N·m)", mae.round(4))
    print("模型", run)
    return run


def load_model(run, metadata):
    from factr2_next.inference.checkpoint import load_checkpoint
    if yaml.safe_load((run/"config.yaml").read_text()).get("nero") != metadata:
        raise ValueError("模型与右从臂绑定或控制模式不匹配")
    loaded = load_checkpoint(run, device="cpu")
    if (loaded.history, loaded.input_size, loaded.output_size) != (HISTORY, 21, 7):
        raise ValueError("模型维度应为 50×21 → 7")
    return loaded


class Monitor:
    def __init__(self, run, metadata):
        from factr2_next.inference.history_buffer import HistoryBuffer
        self.loaded = load_model(run, metadata)
        self.buffer = HistoryBuffer(HISTORY)
        self.last = None

    def update(self, stamp, values):
        import torch
        if self.last is not None and stamp-self.last != PERIOD:
            self.buffer.rows.clear()
        self.last = stamp
        self.buffer.append(*values[:3])
        if not self.buffer.ready:
            return None
        norm = self.loaded.normalization
        x = (self.buffer.array()-norm["x_mean"])/norm["x_std"]
        with torch.inference_mode():
            pred = self.loaded.model(torch.from_numpy(x)[None])[0].numpy()
        residual = values[3] - (pred*norm["y_std"]+norm["y_mean"])
        if not np.isfinite(residual).all():
            raise ValueError("外力矩估计无效")
        return residual
