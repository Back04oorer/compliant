"""Predict the joint position at actuation using only prior receipts and encoders."""

import numpy as np

from .records import OUT, logs, write


def features(q, v, u1, u2, lag):
    return np.stack(
        [v, (u1 - q) * 9.0, (u2 - q) * 9.0, v * np.clip((lag - 12) * 0.1, -1.2, 1.2)],
        -1,
    )


def regression():
    data = list(logs())
    X, Y = [], []
    for a in data:
        # Labels only. The sample at actuation is never a policy input.
        t = a.ack + 4
        rows = np.flatnonzero((t < a.sensor[-1]) & (np.arange(len(t)) >= 2))
        age = a.ack[rows - 1] + 10 - a.sensor[rows]
        feat = features(
            a.q[rows], a.qd[rows], a.u[rows - 1, :7], a.u[rows - 2, :7], age[:, None]
        )
        truth = np.stack([np.interp(t[rows], a.sensor, col) for col in a.q.T], 1)
        X.append(feat)
        Y.append(truth - a.q[rows])
    mask = np.array([a.fit for a in data])
    train_x, train_y = (
        np.concatenate([a for a, use in zip(items, mask) if use]) for items in (X, Y)
    )
    w = np.array(
        [np.linalg.lstsq(train_x[:, k], train_y[:, k], rcond=None)[0] for k in range(7)]
    )
    x, y = (
        np.concatenate([a for a, use in zip(items, mask) if not use])
        for items in (X, Y)
    )
    est = np.einsum("ijk,jk->ij", x, w)
    report = {
        "weights": w,
        "holdout_mae": np.mean(abs(y)),
        "projected_mae": np.mean(abs(y - est)),
    }
    print(report)
    write("predict", report)
    np.save(OUT / "predict.npy", w)


if __name__ == "__main__":
    regression()
