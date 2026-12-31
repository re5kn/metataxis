import numpy as np
import pytest

from metataxis import Law
from metataxis import ensemble as e


def test_one_step_is_the_formula():
    """μ（自分のテンポ）に強さ λ の制約を掛けた式と、play が使う一歩が一致する。"""
    gap, sd = .1, e.WOBBLE * np.sqrt(e.STEP)
    d = np.linspace(-8, 8, 4001) * sd + e.TEMPO * e.STEP
    mu = np.exp(-((d - e.TEMPO * e.STEP) / sd) ** 2 / 2)
    law = Law(-gap * d, e.PULL / e.WOBBLE ** 2, mu)
    mean = law.p @ d
    assert mean == pytest.approx((e.TEMPO + e.PULL * gap) * e.STEP, rel=1e-6)
    assert np.sqrt(law.p @ (d - mean) ** 2) == pytest.approx(sd, rel=1e-6)


def test_everyone_hears_with_the_same_total_weight():
    for r in (1, 2, 8, 45):
        assert e.hearing(r).sum(1) == pytest.approx(np.ones(e.PLAYERS))
    assert e.hearing(0).sum() == 0


def test_wider_hearing_brings_everyone_together():
    whole, near = [], []
    for r in (0, 1, 4, 16):
        x = e.play([r] * 1500, np.random.default_rng(1), runs=24)[1000:]
        whole.append(e.together(x).mean())
        near.append(e.beside(x).mean())
    assert (np.diff(whole) > .1).all() and whole[-1] > .9
    assert whole[1] < .45                    # 隣だけを聞くと、全体はそろわない
    assert near[0] < .1 and near[1] > .75    # それでも隣どうしはそろう


def test_taps_come_once_per_beat():
    x = e.play([45] * 1000, np.random.default_rng(2))[:, 0]
    at, who = e.taps(x)
    assert (np.diff(at) >= 0).all()
    assert np.bincount(who, minlength=e.PLAYERS) == pytest.approx(np.floor(x.max(0)) - np.floor(x[0]))
