import numpy as np
import pytest

from metataxis import melt


def test_alone_has_no_peak_only_a_bend():
    slope = np.array([melt.freedom_slope(s) for s in np.geomspace(.05, 100, 40)])
    assert (np.diff(slope) > -1e-3).all()            # 失う自由は増える一方で、山がない
    assert slope[-1] == pytest.approx(.5, abs=.01)
    assert melt.freedom_slope(melt.crossover()) == pytest.approx(.25, abs=1e-3)


def test_shared_pull_has_two_states_that_separate_with_more_voices():
    valleys = []
    for n in (12, 46, 92):
        ens = melt.Ensemble(n)
        p = ens.law(melt.shared, ens.turning_point()).p
        left, right = p[ens.d < .5].argmax(), p[ens.d >= .5].argmax() + (ens.d < .5).sum()
        valleys.append(p[left:right].min() / min(p[left], p[right]))
    assert valleys[0] > valleys[1] > valleys[2]
    assert valleys[2] < .05


def test_alone_has_one_state():
    ens = melt.Ensemble()
    for s in np.geomspace(.3, 30, 9):
        p = ens.law(melt.alone, s).p
        assert (np.diff(np.sign(np.diff(p[p > 1e-9]))) != 0).sum() <= 1


@pytest.mark.parametrize("energy", [melt.alone, melt.shared])
def test_walk_agrees_with_the_exact_law(energy):
    ens, strength = melt.Ensemble(), 2.5
    law = ens.law(energy, strength)
    x = melt.walk(energy, [strength] * 700, np.random.default_rng(3), sweeps=2)[100:]
    got = (melt.deviation(x) ** 2).mean() / melt.FREE
    assert got == pytest.approx(law.p @ ens.d, rel=.05)


def test_same_onsets_for_both_versions():
    a, b = melt.melting_score(melt.alone), melt.melting_score(melt.shared)
    assert (a[:, 0] == b[:, 0]).all()
    for s in (a, b):
        dev = melt.deviation(s[:, 1])
        assert dev[s[:, 0] < 3].mean() < .1 and dev[s[:, 0] > 27].mean() > .35
