import itertools

import numpy as np
import pytest

from metataxis import Law, scenes


def test_arrange_follows_the_formula():
    """3種類×2回なら、並べ方をすべて数えられる。"""
    orders = sorted({p for p in itertools.permutations([0, 0, 1, 1, 2, 2])
                     if all(a != b for a, b in zip(p, p[1:]))})
    law = Law([scenes.breaks(o, 3) for o in orders], 1.)
    found = scenes.arrange(1., np.random.default_rng(1), 3, 2, steps=400_000, every=20)
    index = {o: i for i, o in enumerate(orders)}
    seen = np.bincount([index[tuple(x)] for x in found], minlength=len(orders)) / len(found)
    assert np.abs(seen - law.p).sum() / 2 < .04


def test_every_piece_uses_the_same_scenes():
    for i, s in enumerate(scenes.STRENGTHS):
        x = scenes.arrange(s, np.random.default_rng(i))
        assert np.bincount(x).tolist() == [scenes.TIMES] * scenes.KINDS
        assert (x[1:] != x[:-1]).all()


def test_strength_is_a_scale_but_chance_blurs_it():
    values = [scenes.spread(s) for s in scenes.STRENGTHS]
    assert (np.diff([v.mean() for v in values]) > 1).all()
    score = scenes.best_score(values, np.random.default_rng(0))
    assert 13 < score.mean() < 15


def test_scenes_are_equally_loud():
    sounds = scenes.palette()
    assert len(sounds) == scenes.KINDS
    assert [np.sqrt((x ** 2).mean()) for x in sounds] == pytest.approx([1] * scenes.KINDS)
    assert {len(x) for x in sounds} == {int(scenes.SCENE * scenes.RATE)}
