import numpy as np
import pytest

from metataxis import Law, fit, melt, methods, passage


def test_bridge_is_the_formula_applied_to_whole_paths():
    """小さな格子で、両端の割合だけを制約した中心の式と、つないだ道が一致する。"""
    n, steps = 5, 4
    move = np.array([[np.exp(-(i - j) ** 2) for j in range(n)] for i in range(n)])
    move /= move.sum(1, keepdims=True)
    x = methods.paths(n, steps)
    mu = np.prod([move[x[:, t], x[:, t + 1]] for t in range(steps - 1)], 0)
    start, end = np.array([.5, 0, .3, 0, .2]), np.array([0, .6, 0, .4, 0])
    ok = (start[x[:, 0]] > 0) & (end[x[:, -1]] > 0)
    x, mu = x[ok], mu[ok]
    phi = np.hstack([np.eye(n)[x[:, 0]], np.eye(n)[x[:, -1]]])
    law = fit(phi, np.r_[start, end], mu, tol=1e-11)

    k = np.linalg.matrix_power(move, steps - 1)[np.ix_([0, 2, 4], [1, 3])]
    a, b = passage.couple(k, start[[0, 2, 4]], end[[1, 3]])
    full_a, full_b = np.zeros(n), np.zeros(n)
    full_a[[0, 2, 4]], full_b[[1, 3]] = a, b
    assert mu * full_a[x[:, 0]] * full_b[x[:, -1]] == pytest.approx(law.p, abs=1e-9)


@pytest.mark.parametrize("name", passage.PATHS)
def test_every_path_joins_the_two_scales(name):
    x = passage.PATHS[name](np.random.default_rng(1), 500, np.linspace(0, 1, 5))
    assert passage.distance(x[0], passage.FIRST).max() < 1e-9
    assert passage.distance(x[-1], passage.LAST).max() < 1e-9
    assert x.min() >= passage.LOW and x.max() <= passage.HIGH


def test_sampled_bridge_matches_the_exact_density():
    u = np.array([0, .03, .5, .9, 1])
    x = passage.bridge_paths(np.random.default_rng(2), 40_000, u)
    for t, row in zip(u[1:-1], x[1:-1]):
        p = passage.bridge_density(t)
        got = np.histogram(row, bins=36, range=(passage.LOW, passage.HIGH))[0] / len(row)
        assert got == pytest.approx(p.reshape(36, -1).sum(1), abs=.006)


def test_bridge_has_no_arrow():
    there = passage.bridge_density(.1)
    back = passage.bridge_density(.9, first=passage.LAST, last=passage.FIRST)
    assert there == pytest.approx(back, abs=1e-12)


def test_onsets_do_not_reveal_the_path():
    scores = [passage.passage_score(n, 5) for n in passage.PATHS]
    assert all((s[:, 0] == scores[0][:, 0]).all() for s in scores)
