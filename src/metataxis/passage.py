"""一つの音階が溶け、別の音階に固まる。両端だけを決めて、あいだの道を選ぶ。

何も制約しないときの道 μ は、音高がでたらめに揺れる歩み（一声部ずつのランダムウォーク）。
「始まりは音階1、終わりは音階2」だけを制約すると、中心の式から道筋全体の確率が決まる。
"""
import numpy as np

from . import melt
from .law import Law
from .sieve import major_scale

LOW, HIGH = melt.LOW, melt.HIGH
FIRST = major_scale(0).points(LOW, HIGH).astype(float)       # ハ長調
LAST = major_scale(6).points(LOW, HIGH).astype(float)        # 嬰ヘ長調（ふるいの余りを6ずらす）
SPREAD = 2.                                                  # 何も制約しない歩みが、全体で動く幅（半音）
HOLD, MOVE = 2., 8.
SECONDS = HOLD + MOVE + HOLD
IMAGES = np.arange(-1, 2)


def fold(x):
    """音域の両端で跳ね返らせる。"""
    y = np.mod(np.asarray(x) - LOW, 2 * (HIGH - LOW))
    return LOW + np.minimum(y, 2 * (HIGH - LOW) - y)


def unfolded(y):
    """跳ね返りをほどいた、y の写し。最後の軸に並べる。"""
    y, width = np.asarray(y, float)[..., None], HIGH - LOW
    return np.concatenate([y + 2 * width * IMAGES, 2 * LOW - y + 2 * width * IMAGES], -1)


def kernel(x, y, spread):
    """x から y へ、spread だけ揺れる歩みで移る密度。"""
    gap = unfolded(y)[None] - np.asarray(x, float)[:, None, None]
    return np.exp(-(gap / spread) ** 2 / 2).sum(-1) / (spread * np.sqrt(2 * np.pi))


def couple(k, start, end, tol=1e-12):
    """両端の割合を守るように、始まりの重み a と終わりの重み b を決める。"""
    b = np.ones(len(end))
    for _ in range(100_000):
        a = start / (k @ b)
        b = end / (k.T @ a)
        if np.abs(a * (k @ b) - start).max() < tol:
            return a, b
    raise RuntimeError("両端に合う道が見つかりません")


def even(points):
    return np.full(len(points), 1 / len(points))


def bridge_density(u, grid=melt.GRID, spread=SPREAD, first=FIRST, last=LAST):
    """道の u（0〜1）の所での音高の分布。"""
    a, b = couple(kernel(first, last, spread), even(first), even(last))
    p = (a @ kernel(first, grid, spread * np.sqrt(u))) * (kernel(grid, last, spread * np.sqrt(1 - u)) @ b)
    return p / p.sum()


def ends(rng, voices, plan):
    """音階1と音階2の音の組を、割合 plan に従って選ぶ。"""
    i = rng.choice(plan.size, voices, p=plan.ravel() / plan.sum())
    return FIRST[i // len(LAST)], LAST[i % len(LAST)]


def bridge_paths(rng, voices, u, spread=SPREAD):
    """最も作為の少ない道。(時点, 声部) の音高を返す。u は 0 から 1 までの時点。"""
    k = kernel(FIRST, LAST, spread)
    a, b = couple(k, even(FIRST), even(LAST))
    x, y = ends(rng, voices, a[:, None] * k * b)
    images = unfolded(y)
    w = np.exp(-((images - x[:, None]) / spread) ** 2 / 2)
    c = np.cumsum(w, 1)
    y = images[np.arange(voices), (c < rng.random(voices)[:, None] * c[:, -1:]).sum(1)]
    free = np.vstack([np.zeros(voices), np.cumsum(
        rng.normal(size=(len(u) - 1, voices)) * np.sqrt(np.diff(u))[:, None], 0)]) * spread
    s = ((u - u[0]) / (u[-1] - u[0]))[:, None]
    return fold(x + free + s * (y - x - free[-1]))


def slide_paths(rng, voices, u):
    """まっすぐ滑る道。どの声部も、低い順に対応する音へ一定の速さで動く。"""
    q = (rng.permutation(voices) + rng.random(voices)) / voices
    x, y = FIRST[(q * len(FIRST)).astype(int)], LAST[(q * len(LAST)).astype(int)]
    return x + u[:, None] * (y - x)


def switch_paths(rng, voices, u):
    """入れ替わる道。声部がばらばらの時に、音階1の音から音階2の音へ跳ぶ。"""
    x, y = rng.choice(FIRST, voices), rng.choice(LAST, voices)
    return np.where(u[:, None] < (rng.permutation(voices) + .5) / voices, x, y)


def handmade_paths(rng, voices, u, top=8, bottom=-5):
    """手で描いた道。強さを一定の比率で弱めて雲にし、同じ比率で強めて音階2に固める。"""
    out = []
    for s in u:
        points = FIRST if s < .5 else LAST
        if s in (0, 1):
            out.append(rng.choice(points, voices))
            continue
        strength = melt.crossover() * 2 ** (top + (bottom - top) * (1 - abs(2 * s - 1)))
        out.append(rng.choice(melt.GRID, voices, p=Law(distance(melt.GRID, points) ** 2, strength).p))
    return np.array(out)


PATHS = {"bridge": bridge_paths, "slide": slide_paths, "switch": switch_paths, "handmade": handmade_paths}


def distance(pitch, points):
    return np.abs(np.asarray(pitch)[..., None] - points).min(-1)


def passage_score(name, seed):
    """(時刻, 音高, 道の進み具合) の列。seed が同じなら、時刻と鳴る声部はどの道でも同じ。"""
    rng = np.random.default_rng(seed)
    at = melt.onsets(rng, SECONDS)
    who = rng.integers(melt.VOICES, size=len(at))
    u = np.clip((at - HOLD) / MOVE, 0, 1)
    grid = np.unique(np.r_[0, u, 1])
    x = PATHS[name](np.random.default_rng([seed, 7]), melt.VOICES, grid)
    return np.column_stack([at, x[np.searchsorted(grid, u), who], u])
