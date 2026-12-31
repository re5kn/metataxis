import numpy as np
import pytest

from metataxis import ensemble, grains
from metataxis import syntaxis as s


@pytest.fixture(scope="module")
def piece():
    return s.compose()


def part(paths, a, b):
    return paths[int(a / s.TICK):int(b / s.TICK)]


def test_scale_freezes_and_melts_suddenly(piece):
    _, paths, _ = piece
    off = np.minimum(s.distance(paths, s.FIRST), s.distance(paths, s.LAST)).mean(1)
    assert part(off, 30, 45).mean() > .2 and part(off, 84, 126).mean() < .05
    assert part(off, 143, 150).mean() < .05 and part(off, 170, 190).mean() > .2


def test_slide_carries_everyone_to_the_other_scale(piece):
    _, paths, _ = piece
    before, after = part(paths, 0, s.SLIDE[0])[-1], part(paths, *s.SLIDE)[-1]
    assert s.distance(part(paths, 143, 150), s.LAST).mean() < .05
    move = after - before
    assert (move > 0).all() and move.max() < 3


def test_players_come_together_and_part(piece):
    _, _, x = piece
    whole = ensemble.together(x)
    at = lambda a, b: whole[int(a / ensemble.STEP):int(b / ensemble.STEP)].mean()
    assert at(0, 76) < .3 and at(120, 155) > .9 and at(176, 192) < .4


def test_players_take_their_places(piece):
    _, paths, _ = piece
    early = np.corrcoef(part(paths, 20, 40).mean(0), s.HOME)[0, 1]
    late = np.corrcoef(part(paths, 100, 120).mean(0), s.HOME)[0, 1]
    assert late > .98 and early < .6


def test_piece_is_reproducible_and_fits_the_range(piece):
    notes, _, _ = piece
    assert (notes == s.compose()[0]).all()
    assert notes[:, 2].min() >= s.LOW and notes[:, 2].max() <= s.HIGH + 1
    assert (np.diff(notes[:, 0]) >= 0).all()


def test_grain_links_cross_one_twentieth_of_a_second():
    """耳で境目と合った 1/20 秒を、曲のはじめで下からまたぎ、終わりで上からまたぐ。"""
    assert s.curve("link", 12) < .05 < s.curve("link", 40)
    assert s.curve("link", 170) > .05 > s.curve("link", 183)
    early, late = s.grain_block((8., 1)), s.grain_block((44., 1))
    assert np.abs(np.diff(early[:, 1])).mean() > 4 * np.abs(np.diff(late[:, 1])).mean()
    assert early[:, 1].min() >= grains.LOW and early[:, 1].max() <= grains.HIGH
