"""粒の結びつき。使う粒も時刻もまったく同じで、並べ方だけが違う雲をつくる。

x は、決まった粒の束を決まった時刻に割り当てる並べ方。μ はどの並べ方も平等。
制約するのは、時間で隣り合う粒の音高の隔たり φ = Σ |p_i - p_{i+1}|。
強さ 0 では互いに無関係な粒になり、強めると隣どうしが近い音高に寄る。
"""
from functools import lru_cache

import numpy as np

from .passage import couple
from .synth import RATE

LOW, HIGH = 55., 103.                  # 約 200 Hz 〜 3.1 kHz
DENSITY = 100                          # 1秒あたりの粒の数
LENGTH = .02                           # 粒の長さ（秒）。粒の階の目安 1/20 秒より短い
SECONDS = 2.5


def chain(strength, cells=120):
    """粒を限りなく並べたときの、隣の粒への移り方。どの音高も均等に使うことは変わらない。"""
    p = LOW + (np.arange(cells) + .5) * (HIGH - LOW) / cells
    gap = np.abs(p[:, None] - p)
    k, even = np.exp(-strength * gap), np.full(cells, 1 / cells)
    a, b = couple(k, even, even, tol=1e-10)
    joint = a[:, None] * k * b
    return gap, joint


def link(strength):
    """(隣との隔たりの平均〔半音〕, 結びつきが 1/e に弱まるまでの時間〔秒〕)"""
    gap, joint = chain(strength)
    move = joint * len(joint)
    second = np.sort(np.linalg.eigvalsh((move + move.T) / 2))[-2]
    memory = 0. if second < 1e-9 else float(-1 / np.log(second))
    return float((gap * joint).sum()), memory / DENSITY


@lru_cache
def strength_for_memory(seconds):
    lo, hi = 1e-3, 10.
    for _ in range(20):
        mid = float(np.sqrt(lo * hi))
        lo, hi = (mid, hi) if link(mid)[1] < seconds else (lo, mid)
    return mid


def bag(rng, seconds=SECONDS):
    """粒の束。(時刻, 音高) で、音高は音域に均等にばらまく。"""
    n = int(DENSITY * seconds)
    at = np.sort(rng.uniform(0, seconds, n))
    pitch = LOW + (np.arange(n) + rng.random(n)) * (HIGH - LOW) / n
    return at, rng.permutation(pitch)


def arrange(pitch, strength, rng, sweeps=400):
    """粒を二つずつ入れ替えて、中心の式に従う並べ方を得る。使う粒は変わらない。"""
    p = rng.permutation(pitch).tolist()
    n = len(p)
    if strength == 0:
        return np.array(p)

    def pull(i, value, skip):
        return sum(abs(value - p[j]) for j in (i - 1, i + 1) if 0 <= j < n and j != skip)

    # 遠くの粒との入れ替えだけでは動きにくいので、ひと続きの粒を裏返す動きも混ぜる。
    picks = rng.integers(0, n, (sweeps * n, 2)).tolist()
    luck = (-np.log(rng.random(sweeps * n))).tolist()
    for step, ((i, j), limit) in enumerate(zip(picks, luck)):
        if i == j:
            continue
        if step % 2:
            cost = pull(i, p[j], j) + pull(j, p[i], i) - pull(i, p[i], j) - pull(j, p[j], i)
            if strength * cost <= limit:
                p[i], p[j] = p[j], p[i]
        else:
            i, j = min(i, j), max(i, j)
            cost = 0.
            if i > 0:
                cost += abs(p[i - 1] - p[j]) - abs(p[i - 1] - p[i])
            if j < n - 1:
                cost += abs(p[j + 1] - p[i]) - abs(p[j + 1] - p[j])
            if strength * cost <= limit:
                p[i:j + 1] = p[i:j + 1][::-1]
    return np.array(p)


def render(at, pitch, phases, seconds=SECONDS):
    """粒を重ねてモノラルの波形にする。粒の位相は音高ごとに決まり、並べ方によらない。"""
    n = int(LENGTH * RATE)
    t = np.arange(n) / RATE
    shape = np.sin(np.pi * np.arange(n) / n) ** 2
    out = np.zeros(int((seconds + LENGTH) * RATE) + 1)
    for s, p in zip(at, pitch):
        f = 440 * 2 ** ((p - 69) / 12)
        i = int(s * RATE)
        # 高い粒ほど耳につくので、周波数の平方根で弱める。
        out[i:i + n] += shape * np.sin(2 * np.pi * f * t + phases[p]) * (440 / f) ** .5
    return out
