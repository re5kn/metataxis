"""曲の階。使う場面はまったく同じで、並べ方だけが違う曲をつくる。

x は、6種類の場面を4回ずつ使う24場面の並べ方。μ は「同じ場面を続けない」並べ方のどれも平等。
制約するのは、6場面前（12秒前）と違う場面が来た回数 φ。強めるほど、同じ順番が戻ってくる。
"""
import numpy as np

from . import grains
from .sieve import major_scale
from .synth import RATE, pluck

KINDS, TIMES = 6, 4
SCENE = 2.                             # 場面の長さ（秒）
SECONDS = KINDS * TIMES * SCENE


def breaks(order, lag=KINDS):
    """lag だけ前と違う場面が来た回数。"""
    order = np.asarray(order)
    return int((order[lag:] != order[:-lag]).sum())


def arrange(strength, rng, kinds=KINDS, times=TIMES, steps=20_000, every=None):
    """場面を二つずつ入れ替えて、中心の式に従う並べ方を得る。every を決めると、途中の並べ方も返す。"""
    n = kinds * times
    x = [k for _ in range(times) for k in rng.permutation(kinds).tolist()]
    while any(a == b for a, b in zip(x, x[1:])):
        x = rng.permutation(x).tolist()

    def cost(i, j):
        """i と j に関わる所だけの φ。"""
        ends = {t for k in (i, j) for t in (k, k + kinds) if kinds <= t < n}
        return sum(x[t] != x[t - kinds] for t in ends)

    def repeats(k):
        return (k > 0 and x[k] == x[k - 1]) or (k < n - 1 and x[k] == x[k + 1])

    out = []
    picks = rng.integers(0, n, (steps, 2)).tolist()
    luck = (-np.log(rng.random(steps))).tolist()
    for step, ((i, j), limit) in enumerate(zip(picks, luck)):
        if x[i] != x[j]:
            before = cost(i, j)
            x[i], x[j] = x[j], x[i]
            if repeats(i) or repeats(j) or strength * (cost(i, j) - before) > limit:
                x[i], x[j] = x[j], x[i]
        if every and step % every == every - 1:
            out.append(x.copy())
    return np.array(out) if every else np.array(x)


def palette(seed=1954):
    """6種類の場面の音。どれも2秒で、音量（RMS）は同じ。"""
    rng = np.random.default_rng(seed)
    n = int(SCENE * RATE)

    def plucks(at, pitch):
        out = np.zeros(n + 3 * RATE)
        for t, p in zip(at, pitch):
            x, i = pluck(p, 1.), int(t * RATE)
            out[i:i + len(x)] += x
        return out[:n]

    def cloud(strength):
        at, pitch = grains.bag(rng, SCENE)
        order = grains.arrange(pitch, strength, rng)
        return grains.render(at, order, {p: rng.uniform(0, 2 * np.pi) for p in pitch}, SCENE)[:n]

    scale = major_scale()
    sounds = [
        plucks(np.arange(12) / 6, rng.permutation(scale.points(77, 96))[:12]),       # 高い音階の点
        plucks(np.sort(rng.uniform(0, 1.9, 24)), rng.uniform(36, 50, 24)),           # 低い雲
        plucks(np.arange(8) / 4, np.full(8, 62.)),                                   # 一つの音の脈
        plucks(np.zeros(5), [50, 57, 62, 67, 72]),                                   # 和音
        cloud(0),                                                                    # 無関係な粒
        cloud(grains.strength_for_memory(.4)),                                       # 結びついた粒
    ]
    edge, tail = int(.01 * RATE), int(.12 * RATE)
    out = []
    for x in sounds:
        x[:edge] *= np.linspace(0, 1, edge)
        x[-tail:] *= np.linspace(1, 0, tail)
        out.append(x / np.sqrt((x ** 2).mean()))
    return out


def render(order, sounds):
    return np.concatenate([sounds[k] for k in order])


STRENGTHS = [4., 2.5, 2., 1.5, 1., 0.]


def spread(strength, seed=0, runs=4000):
    """この強さで現れる φ の値。偶然のばらつきを見るために、たくさんの並べ方を集める。"""
    found = arrange(strength, np.random.default_rng(seed), steps=runs * 100, every=100)
    return np.array([breaks(x) for x in found[runs // 20:]])


def best_score(values, rng, tries=20_000):
    """φ を正確に数えられる聞き手が、強さの違う曲を並べたときの、正しい順の組の割合。同点は半分と数える。"""
    draw = np.array([rng.choice(v, tries) for v in values])
    right = [(a < b) + .5 * (a == b) for i, a in enumerate(draw) for b in draw[i + 1:]]
    return np.sum(right, 0)
