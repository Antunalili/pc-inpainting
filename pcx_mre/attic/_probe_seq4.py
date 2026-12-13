"""Capacity probe for the revised nonlinear task (review only).

The instruction fixes 16 units.  This asks whether 16 units is enough to beat
the closed-form linear AR(1) baseline, which is the only comparison that makes
the experiment informative.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from _probe_seq3 import generate, train_net  # noqa: E402


def main():
    _, C, s, x = generate()
    for units in (4, 16, 32, 64, 128):
        train_net(x, units=units, seed=0, report=True)


if __name__ == '__main__':
    main()
