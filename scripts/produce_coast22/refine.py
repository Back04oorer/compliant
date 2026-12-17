"""Refine the momentum policy with end-state costs for the next pickup."""

from .train import learn

if __name__ == "__main__":
    learn(steps=56, refine=True)
