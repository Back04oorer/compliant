"""Collect supervised recovery labels at states visited by the initial direct actor."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np

from . import produce_direct as direct
from . import produce_servo as servo


class Relabel(direct.Direct):
    motor = servo.Servo.motor
    brake, weights, rate = servo.Servo.brake, servo.Servo.weights, servo.Servo.rate
    friction, cap, accel = servo.Servo.friction, servo.Servo.cap, servo.Servo.accel

    def __init__(self):
        super().__init__()
        self.acc = np.zeros(self.m.nv)
        self.torque = np.zeros(self.m.nv)
        self.loss = self.m.dof_frictionloss[self.vel]
        self.ridge = np.eye(6)*1e-5

    def act(self, name, phase, age, goal, yaw, opened=0):
        target, gap = super().act(name, phase, age, goal, yaw, opened)
        if phase in ('approach', 'transfer'):
            expert = servo.Servo.feedback(self, goal, yaw, self.rate)
            self.extra.append((self.samples[-1][0], direct.encode(self, expert, .084)))
        return target, gap


def initialize(weights, actor):
    global table, selector
    table, selector = Relabel(), weights
    table.actor = actor


def collect(seed):
    table.extra = []
    table.explore = bool(seed%2)
    list(direct.fast.run(table, selector, seed, 4))
    return np.hstack([np.array(x) for x in zip(*table.extra)])


def main():
    output = direct.OUT
    args = (direct.ppo.load(direct.fast.CHECKPOINT), direct.load(output/'bc.npz'))
    with ProcessPoolExecutor(12, initializer=initialize, initargs=args, mp_context=mp.get_context('spawn')) as pool:
        data = np.vstack(list(pool.map(collect, range(253000, 253384))))
    print('recovery labels', data.shape)
    np.save(output/'extra.npy', data)


if __name__ == '__main__':
    main()
