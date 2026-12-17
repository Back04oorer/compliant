import numpy as np

from .bench import b, batch, dev, policy, save, stats

if __name__ == "__main__":
    with b.pool(12, "train") as ex:
        tasks = dev()
        for label, raw in [
            ("s3", [0, 0, 0, 0, 0, 0, 0.35]),
            ("s5", [0, 0, 0, 0, 0, 0, 0.63]),
            ("s7", [0, 0, 0, 0, 0, 0, 1.05]),
            ("s6j", [0.05, 0.37, 0, 0, 0.33, 0.14, 0.81]),
        ]:
            w = np.zeros(policy.SHAPE)
            w[0] = raw
            rows = batch(ex, tasks, w)
            print(label, stats(rows), flush=True)
            save(label + ".json", rows)
