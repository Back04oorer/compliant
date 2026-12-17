"""Estimate effective plant response from ack-anchored open-loop playback."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import mujoco as mj
import numpy as np

from scripts.produce_side.bench import SHAPE, scene

from .records import OUT, logs, write


def init():
    global t, data
    data = list(logs())
    t = scene("banana", SHAPE["banana"][0])
    # Isolate servo response. Score jaw motion only on low effort free travel.
    t.m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_CONTACT)


def simulate(job):
    k, kd = job
    a = data[k]
    d, m = t.d, t.m
    mj.mj_resetData(m, d)
    m.actuator_biasprm[:7, 2] = t.original["actuator_biasprm"][:7, 2] * kd
    d.qpos[t.pos] = a.q[0]
    d.qpos[t.fingers] = [a.jaw[0] * 0.5, -a.jaw[0] * 0.5]
    d.qvel[t.vel] = a.qd[0]
    n = int(a.ack[-1]) + 101
    ii = np.searchsorted(np.rint(a.ack), np.arange(n), side="right") - 1
    ctrl = np.column_stack((a.u[:, :7], a.u[:, 7] * 0.5, -a.u[:, 7] * 0.5))
    out = np.empty((n, 8))
    for i, j in enumerate(ii):
        d.ctrl[:] = ctrl[j]
        out[i, :7] = d.qpos[t.pos]
        out[i, 7] = d.qpos[t.fingers[0]] - d.qpos[t.fingers[1]]
        mj.mj_step(m, d)
    return out


def free(a):
    # Proxy only. Exclude load, test lift and 100ms following a loaded sample.
    heavy = (abs(a.effort) > 0.62) | (a.phase == "probe")
    valid = np.convolve(heavy, np.ones(10), "full")[: len(heavy)] == 0
    return valid & (a.sensor > 100) & (a.jaw > 0.031)


def errors(a, pred, shifts):
    i = np.clip(
        np.rint(a.sensor).astype(int)[None, :] - shifts[:, None], 0, len(pred) - 1
    )
    e = pred[i] - np.column_stack([a.q, a.jaw])
    arm = a.sensor > 55
    jaw = free(a)
    return np.column_stack(
        [np.mean(e[:, arm, :7] ** 2, axis=1), np.mean(e[:, jaw, 7] ** 2, axis=1)]
    )


def main():
    data = list(logs())
    mask = np.array([a.fit for a in data])
    gains = np.arange(80, 126, 5) / 100
    grid = np.arange(-8, 41)
    with ProcessPoolExecutor(
        12, initializer=init, mp_context=mp.get_context("spawn")
    ) as pool:

        def predict(v):
            return list(pool.map(simulate, [(k, v) for k in range(len(data))]))

        errors_grid = []
        for g in gains:
            curves = predict(g)
            errors_grid.append(
                [errors(a, p, grid) for a, p in zip(data, curves, strict=True)]
            )
            if g == 1:
                reference = curves
        cost = np.array(errors_grid)
        choice = cost[:, mask].mean(1).min(1)[:, :7].argmin(0)
        kd = gains[choice]
        fit = predict(kd)
    cost2 = np.array([errors(a, p, grid) for a, p in zip(data, fit, strict=True)])
    loss = cost2[mask].mean(0)
    # One common arm delay plus a separate gripper response.
    arm = grid[np.argmin(loss[:, :7].mean(1))]
    jaw = grid[np.argmin(loss[:, 7])]

    def score(pred, corr, cut):
        err = []
        for a, p, keep in zip(data, pred, cut, strict=True):
            if not keep:
                continue
            if corr:
                k = np.rint(a.sensor).astype(int)
                ja, jw = arm, jaw
            else:
                # Old simulation reads q at each target tick and buffers jaw 10 ms.
                k = np.rint(a.ack).astype(int)
                ja, jw = 0, 10
            ia = np.clip(k - ja, 0, len(p) - 1)
            ij = np.clip(k - jw, 0, len(p) - 1)
            err.append((p[ia, :7] - a.q, np.where(free(a), p[ij, 7] - a.jaw, np.nan)))
        q, w = [np.concatenate(x) for x in zip(*err)]
        return {
            "mae": np.mean(abs(q)),
            "per_axis": np.mean(abs(q), 0),
            "rmse": np.mean(q * q) ** 0.5,
            "jaw_mae_mm": np.nanmean(abs(w)) * 1000,
        }

    print("KD", kd, "timing", arm, jaw, "per_axis", grid[loss.argmin(0)], flush=True)
    dr = np.column_stack(
        [grid[cost2[:, :, :7].mean(2).argmin(1)], grid[cost2[:, :, 7].argmin(1)]]
    )
    print("episode fit lag", np.percentile(dr[mask], [5, 50, 95], axis=0))
    # Holdout clocks are never selected for domain randomization.
    bank = {}
    for k, a in enumerate(data):
        if not a.fit:
            continue
        bank[str(k)] = np.stack(
            [np.diff(a.ack), a.ack[:-1] - a.sensor[:-1], a.bridge[:-1] - a.sensor[:-1]],
            1,
        )
    np.savez(OUT / "clocks.npz", **bank)
    report = {
        "kd": kd,
        "arm_ms": arm,
        "jaw_ms": jaw,
        "calibration_delays": dr[mask],
        "training_episodes": int(mask.sum()),
        "holdout_episodes": int((~mask).sum()),
    }
    for part, cut in (("fit", mask), ("test", ~mask)):
        report[part] = {
            "original": score(reference, False, cut),
            "calibrated": score(fit, True, cut),
        }
        print(part, report[part])
    write("plant", report)


if __name__ == "__main__":
    main()
