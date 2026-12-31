import itertools

import numpy as np
import pytest

from metataxis import Law, grains


def test_every_cloud_uses_the_same_grains():
    rng = np.random.default_rng(1)
    _, pitch = grains.bag(rng)
    for s in (0, .2):
        assert sorted(grains.arrange(pitch, s, rng)) == sorted(pitch)


def test_arrange_follows_the_formula():
    """5粒なら120通りの並べ方をすべて数えられる。"""
    pitch, strength = np.array([0., 1, 3, 4, 8]), .3
    orders = np.array(list(itertools.permutations(pitch)))
    law = Law(np.abs(np.diff(orders)).sum(1), strength)
    rng = np.random.default_rng(2)
    index = {tuple(o): i for i, o in enumerate(orders)}
    seen = np.zeros(len(orders))
    for _ in range(12_000):
        seen[index[tuple(grains.arrange(pitch, strength, rng, sweeps=12))]] += 1
    assert np.abs(seen / seen.sum() - law.p).sum() / 2 < .06


def test_long_cloud_agrees_with_the_endless_chain():
    rng = np.random.default_rng(3)
    s = grains.strength_for_memory(.1)
    got = [np.abs(np.diff(grains.arrange(grains.bag(rng)[1], s, rng, 200))).mean() for _ in range(8)]
    assert np.mean(got) == pytest.approx(grains.link(s)[0], rel=.06)


def test_link_grows_with_strength():
    gaps, memory = zip(*(grains.link(s) for s in (0, .1, .2, .4)))
    assert (np.diff(gaps) < 0).all() and (np.diff(memory) > 0).all()
    assert gaps[0] == pytest.approx((grains.HIGH - grains.LOW) / 3, rel=1e-3)


def test_loudness_and_spectrum_stay_the_same():
    rng = np.random.default_rng(4)
    at, pitch = grains.bag(rng)
    phases = {p: rng.uniform(0, 2 * np.pi) for p in pitch}
    strong = grains.strength_for_memory(.2)
    edges = (np.geomspace(200, 3000, 6) * grains.SECONDS).astype(int)
    level = [[], []]
    for _ in range(12):
        for k, s in enumerate((0, strong)):
            x = grains.render(at, grains.arrange(pitch, s, rng, 200), phases)
            level[k].append(np.add.reduceat(np.abs(np.fft.rfft(x)) ** 2, edges)[:-1])
    a, b = (10 * np.log10(np.mean(v, 0)) for v in level)
    assert np.abs(a - b).max() < 1
