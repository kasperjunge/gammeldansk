import math

import pytest

from gammeldansk.core.config import ScheduleConfig
from gammeldansk.core.schedule import learning_rate


def test_warmup_then_stable():
    s = ScheduleConfig(warmup=10, cooldown=0.0)
    assert learning_rate(1, 100, 1.0, s) == pytest.approx(0.1)
    assert learning_rate(10, 100, 1.0, s) == 1.0
    assert learning_rate(100, 100, 1.0, s) == 1.0


@pytest.mark.parametrize("shape", ["linear", "1-sqrt"])
def test_cooldown_ends_at_min(shape):
    s = ScheduleConfig(warmup=0, cooldown=0.2, shape=shape, min_lr=0.01)
    assert learning_rate(80, 100, 1.0, s) == 1.0
    assert learning_rate(100, 100, 1.0, s) == pytest.approx(0.01)
    mid = learning_rate(90, 100, 1.0, s)
    want = 0.5 if shape == "linear" else 1 - math.sqrt(0.5)
    assert mid == pytest.approx(0.01 + 0.99 * want)


def test_pure_function_of_step():
    s = ScheduleConfig(warmup=5, cooldown=0.5, shape="1-sqrt")
    a = [learning_rate(i, 50, 3e-4, s) for i in range(1, 51)]
    b = [learning_rate(i, 50, 3e-4, s) for i in reversed(range(1, 51))][::-1]
    assert a == b
    assert all(x >= 0 for x in a)
