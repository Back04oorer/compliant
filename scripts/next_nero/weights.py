"""Passive right NERO MIT static-load check. No actuator or feedback output."""
import argparse
from contextlib import closing, nullcontext
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin

from can_by_serial import resolve_can
from .pipeline import KEYS
from .stream import Decoder, HISTORY, PERIOD, listen

URDF = Path(__file__).resolve().parents[2]/"dual_arm_teleop/agx_arm_urdf/nero/urdf"
OUTPUT = Path("runs/nero_next/mit/weight_tests")
G = 9.80665
# Same nominal settings as NeroGravityNode, for the original estimator only.
A_SCALE = np.array([1., .96, .97, .95, 1., 1., 1.])
SPAN_DEG = .25
PAIR_DEG = .5
MIN_REF_NM = .05
# Side photo: bolt axis about 35 mm behind the URDF fingertip at Z=135.8 mm.
INVERTED_Z_MM = 100.


class Geometry:
    def __init__(self, point_mm):
        self.point = np.asarray(point_mm, dtype=float) / 1000
        if self.point.shape != (3,) or not np.isfinite(self.point).all():
            raise ValueError("请给出 gripper_base 下 X Y Z 三个有限坐标，单位 mm")
        # The two teleop XACRO files contain only static includes, links and joints.
        root = ET.parse(URDF/"nero_description.urdf").getroot()
        for name in ("nero_with_gripper_flange_description", "nero_with_gripper_description"):
            root.extend(x for x in ET.parse(URDF/f"{name}.xacro").getroot()
                        if x.tag in ("joint", "link"))
        self.model = pin.buildModelFromXML(ET.tostring(root, encoding="unicode"))
        self.data = self.model.createData()
        self.frame = self.model.getFrameId("gripper_base")
        if (self.frame >= self.model.nframes or
                list(self.model.names)[1:8] != [f"joint{i}" for i in range(1, 8)]):
            raise ValueError("夹爪基座或七轴顺序与模型不符")

    def configuration(self, q):
        full = pin.neutral(self.model)
        full[:7] = q
        return full

    def reference(self, q, grams):
        # NEXT = measured motor torque - free-motion prediction. At rest the
        # motors counteract the downward load, so compare to +mg dz/dq.
        full = self.configuration(q)
        J = pin.computeFrameJacobian(self.model, self.data, full, self.frame,
                                     pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        offset = pin.updateFramePlacement(self.model, self.data, self.frame).rotation @ self.point
        linear = J[:3, :7].T + np.cross(J[3:, :7].T, offset)
        return (grams / 1000 * G) * linear[:, 2]

    def gravity(self, q):
        full = self.configuration(q)
        full = np.clip(full, self.model.lowerPositionLimit, self.model.upperPositionLimit)
        return pin.computeGeneralizedGravity(self.model, self.data, full)[:7] * A_SCALE


class Retry(ValueError):
    """Keep the recording, but require a new uninterrupted static window."""


def capture(interface):
    decoder = Decoder("mit")
    start = time.monotonic()
    started = False
    for row in listen(interface, decoder):
        if row is None:
            if started or time.monotonic()-start > 5:
                raise Retry(decoder.reason or "采样中断")
            continue
        started = True
        yield row


def record_attempt(folder, attempt, trial, grams, count, rows):
    """Archive all decoded samples before screening or running inference."""
    path = folder/f"attempt_{attempt:03d}.npz"
    samples = []
    try:
        for row in rows:
            samples.append(row)
            if len(samples) > 1 and row[0] - samples[-2][0] != PERIOD:
                raise Retry("时间戳不连续")
            if len(samples) == count:
                break
        else:
            raise Retry("数据流提前结束")
    finally:
        stamps = np.array([t for t, _ in samples], dtype=np.int64)
        raw = (np.stack([x for _, x in samples]) if samples else
               np.empty((0, len(KEYS), 7), dtype=np.float32))
        channels = dict(zip(KEYS, raw.transpose(1, 0, 2)))
        with path.open("xb") as f:
            np.savez_compressed(f, trial=trial, attempt=attempt, grams=grams,
                                expected_count=count, stamp_ns=stamps, **channels)
        print(f"已保存 {path.name}（{len(stamps)}/{count} 帧）")
    return stamps, raw


def stable_pose(stamps, raw):
    if (raw.shape != (len(stamps), len(KEYS), 7) or len(stamps) < HISTORY
            or not np.all(np.diff(stamps) == PERIOD) or not np.isfinite(raw).all()):
        raise Retry("数据不完整或采样间断")
    q = raw[:, 0].astype(float)
    span = np.rad2deg(np.ptp(q, axis=0))
    i = int(np.argmax(span))
    if span[i] > SPAN_DEG:
        raise Retry(f"J{i+1} 静止窗口摆幅 {span[i]:.3f}° 超过 {SPAN_DEG}°")
    return q[HISTORY-1:].mean(axis=0)


def pose_change(q, baseline):
    delta = np.rad2deg(q-baseline) if baseline is not None else np.zeros(7)
    warning = np.abs(delta) > PAIR_DEG
    if warning.any():
        axes = "、".join(f"J{i+1} {delta[i]:+.3f}°" for i in np.flatnonzero(warning))
        print(f"相对空载 {axes}，超过 {PAIR_DEG}°。仍按负载实测姿态逐帧计算。"
              "两段姿态不同，扣除空载后的误差也可能包含姿态影响。")
    return delta, warning


def estimate(monitor, stamps, raw):
    # Run on the completed block so inference latency cannot interrupt capture.
    monitor.buffer.rows.clear()
    monitor.last = None
    outputs = [monitor.update(t, values) for t, values in zip(stamps, raw)]
    residual = np.stack(outputs[HISTORY-1:]).astype(float)
    if residual.shape != (len(raw)-HISTORY+1, 7) or not np.isfinite(residual).all():
        raise ValueError("NEXT 未产生完整估计")
    return residual


def error_stats(diff, target):
    bias = diff.mean()
    return dict(bias_nm=bias, abs_error_nm=abs(bias),
                relative_pct=(100*abs(bias/target) if abs(target) >= MIN_REF_NM else None),
                mae_nm=np.abs(diff).mean(), rmse_nm=np.sqrt(np.mean(diff**2)))


def compare(ref, empty, loaded, a_delta, pose_delta, warning):
    delta = loaded - empty.mean(axis=0)
    for i, target in enumerate(ref.mean(axis=0)):
        raw_stats = error_stats(loaded[:, i]-ref[:, i], target)
        corrected = error_stats(delta[:, i]-ref[:, i], target)
        yield dict(joint=f"J{i+1}", ref_nm=target, empty_nm=empty[:, i].mean(),
                   loaded_nm=loaded[:, i].mean(), next_delta_nm=delta[:, i].mean(),
                   **{f"raw_{key}": value for key, value in raw_stats.items()}, **corrected,
                   empty_std_nm=empty[:, i].std(), loaded_std_nm=loaded[:, i].std(),
                   a_delta_nm=a_delta[i], a_abs_error_nm=abs(a_delta[i]-target),
                   pose_delta_deg=pose_delta[i], pose_warning=bool(warning[i]),
                   pair_warning=bool(warning.any()))


def report(path, trial, grams, result):
    def percent(value):
        return "—" if value is None else f"{value:.1f}%"

    print(f"\n新增 {grams:g} g    NEXT (N·m)    校正 = 原始减空载均值    — 参考过小，不计百分比")
    print("轴      理论    原始  绝对差    MAE   相对差  |   校正  绝对差    MAE   相对差")
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["trial", "grams", *result[0]])
        if f.tell() == 0:
            writer.writeheader()
        for row in result:
            print(f"{row['joint']}  {row['ref_nm']:+7.3f} {row['loaded_nm']:+7.3f} "
                  f"{row['raw_abs_error_nm']:7.3f} {row['raw_mae_nm']:6.3f} "
                  f"{percent(row['raw_relative_pct']):>8}  |{row['next_delta_nm']:+7.3f} "
                  f"{row['abs_error_nm']:7.3f} {row['mae_nm']:6.3f} "
                  f"{percent(row['relative_pct']):>8}")
            writer.writerow(dict(trial=trial, grams=grams, **row))


def synthetic(geom, grams, count, *, inverted_1kg=False):
    # Inject a known 5% gain error into otherwise identical input histories.
    from .stream import GAIN
    # The inverted-load visualization has gripper_base +X vertical and +Z horizontal.
    # This pose supplies synthetic inputs only. Real trials always use measured angles.
    if inverted_1kg:
        q = np.array([.63767569, -.40337798, 2.28225921, 1.64787159,
                      .22364912, -.27162440, -.34561279])
    else:
        q = np.array([.25, -.5, .1, 1., -.4, .3, .2])
    vals = np.zeros((count, len(KEYS), 7), np.float32)
    vals[:, 0] = vals[:, 2] = q
    vals[:, 3] = geom.gravity(q) + .95*geom.reference(q, grams)
    vals[:, 4] = vals[:, 3] / GAIN
    return np.arange(1, count+1, dtype=np.int64)*PERIOD, vals


def parameters(args):
    if getattr(args, "inverted_1kg", False):
        if args.grams is not None or args.point_mm is not None:
            raise ValueError("--1kg 已指定质量与作用点。自定义时请去掉 --1kg")
        args.grams = [1000.]
        args.point_mm = [0., 0., INVERTED_Z_MM]
        args.point_source = "photo_estimate_inverted_bolt"
        print("倒置砝码预设 · 圆盘在上，螺杆竖直向下。假设新增总质量为 1000 g，"
              f"重力线穿过夹爪中线。Z ≈ {INVERTED_Z_MM:g} mm 为照片估值，未经实测。")
    if args.grams is None:
        args.grams = [100., 200.] if args.demo else [
            float(x) for x in input("各轮相对空载的新增总质量 (g)，空格分隔 › ").split()]
    if not args.grams or not all(np.isfinite(g) and g > 0 for g in args.grams):
        raise ValueError("新增质量必须为有限正数，单位 g")
    if args.point_mm is None:
        args.point_mm = [0., 0., 129.] if args.demo else [
            float(x) for x in input("重心或垂直悬挂点相对 gripper_base 的 X Y Z (mm)，空格分隔 › ").split()]
    return Geometry(args.point_mm)


def run(args):
    from .feedback import RUN, load_feedback_model

    if args.demo:
        print("离线演示 · 合成数据 · 注入 5% 比例误差 · 不连接 CAN")
    else:
        print("右从臂 MIT 只读测量。不会控制、保持或停止机械臂，也不会关闭其他进程的力反馈。")
        print("仅供异常已排除、现场确认安全且力反馈已关闭的独立静态测试。")
        print("假定底座 +Z 竖直向上、夹爪开度不变，除新增重量外无其他接触或支撑。")
        if not sys.stdin.isatty():
            raise ValueError("请在交互终端使用，离线演示用 --demo")
    geom = parameters(args)
    binding = os.environ["NERO_RIGHT_FOLLOWER_CAN"]
    monitor = load_feedback_model(binding)
    interface = None
    if not args.demo:
        interface = resolve_can(binding[7:]) if binding.startswith("serial:") else binding
    print(f"作用点 {args.point_mm} mm  每段有效 {args.seconds} 秒  新增质量 {args.grams} g")
    folder = OUTPUT/(("demo_" if args.demo else "")+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    folder.mkdir(parents=True)
    info = dict(vars(args), model=str(RUN), frame="gripper_base", binding=binding,
                g_m_s2=G, period_ns=PERIOD, history=HISTORY, min_ref_nm=MIN_REF_NM,
                max_span_deg=SPAN_DEG, pair_warning_deg=PAIR_DEG, a_scale=A_SCALE.tolist())
    (folder/"session.json").write_text(json.dumps(info, indent=2, allow_nan=False))
    print("保存目录", folder)
    measure(args, geom, monitor, interface, folder)


def measure(args, geom, monitor, interface, folder):
    count = args.seconds*100 + HISTORY-1
    baseline = None
    attempt = 0
    for trial, grams in enumerate([0., *args.grams]):
        while True:
            if not args.demo:
                key = input(f"\n第 {trial} 段 · {'空载基准' if not trial else f'新增 {grams:g} g'}"
                            " · 确认静止后 R 回车采样，Q 回车退出 › ").strip().lower()
                if key == "q":
                    return
                if key != "r":
                    continue
            attempt += 1
            if not args.demo:
                print(f"等待连续 MIT 数据，含预热共 {count/100:.2f} 秒，Ctrl+C 可退出")
            try:
                if args.demo:
                    stream = nullcontext(zip(*synthetic(geom, grams, count, inverted_1kg=args.inverted_1kg)))
                else:
                    stream = closing(capture(interface))
                with stream as rows:
                    stamps, raw = record_attempt(folder, attempt, trial, grams, count, rows)
                q = stable_pose(stamps, raw)
                break
            except Retry as exc:
                with (folder/"retries.jsonl").open("a") as f:
                    print(json.dumps(dict(attempt=attempt, trial=trial, reason=str(exc)),
                                     ensure_ascii=False), file=f)
                if args.demo:
                    raise
                print(f"{exc}。本次保留原始数据，不计入静态结果，请重采这一段。")
        pose_delta, warning = pose_change(q, baseline)
        residual = estimate(monitor, stamps, raw)
        motor = raw[HISTORY-1:, 3].astype(float).mean(axis=0)
        a = motor - geom.gravity(q)
        ref = np.stack([geom.reference(angles, grams) for angles in raw[HISTORY-1:, 0]])
        np.savez_compressed(folder/f"trial_{trial:02d}.npz", attempt=attempt, grams=grams, stamp_ns=stamps,
                            **dict(zip(KEYS, raw.transpose(1, 0, 2))), q_mean_rad=q,
                            next_stamp_ns=stamps[HISTORY-1:], next_nm=residual,
                            ref_series_nm=ref, ref_nm=ref.mean(axis=0), a_mean_nm=a,
                            pose_delta_deg=pose_delta, pose_warning=warning, pair_warning=warning.any())
        print("平均角度 (°)", np.round(np.rad2deg(q), 3))
        if trial == 0:
            baseline, empty, a_empty = q, residual, a
            print("空载 NEXT 均值 (N·m)", np.round(empty.mean(axis=0), 3))
        else:
            result = list(compare(ref, empty, residual, a-a_empty, pose_delta, warning))
            report(folder/"summary.csv", trial, grams, result)
            if args.inverted_1kg:
                print(f"作用线水平偏移 10 mm 时，单轴参考力矩最多变化 {G*.01:.3f} N·m。")
    print("结果见", folder/"summary.csv")
    print("CSV 另含两组 RMSE、波动、姿态提示与 A 近似。此测试不验证动态接触或夹持力。")


def main():
    parser = argparse.ArgumentParser(prog="./scripts/nero_next weights",
                                     description="右从臂 NEXT 静态砝码验证，每次运行验证一个姿态。")
    parser.add_argument("--demo", action="store_true", help="离线合成演示，不连接 CAN")
    parser.add_argument("--1kg", dest="inverted_1kg", action="store_true",
                        help=f"倒置砝码预设，总质量 1000 g，照片估计作用点 (0, 0, {INVERTED_Z_MM:g}) mm")
    parser.add_argument("--grams", type=float, nargs="+", help="各轮相对空载的新增总质量 (g)")
    parser.add_argument("--point-mm", type=float, nargs=3, metavar=("X", "Y", "Z"),
                        help="gripper_base 下的作用点坐标 (mm)")
    parser.add_argument("--seconds", type=int, default=3, choices=range(1, 31),
                        metavar="N", help="每段有效秒数，1 到 30，默认 3")
    run(parser.parse_args())


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        sys.exit("\n已退出测量，其他控制进程状态不变")
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        sys.exit(f"测量未完成，{exc}")
