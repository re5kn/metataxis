"""『Syntaxis』：六つの部門をすべて使った一曲（3分12秒）。

46人の奏者と、一つの粒の雲。曲の形は場面の並びではなく、制約の強さと聞く範囲を動かした跡になる。
音高の式は、二つの制約を足したもの。
    P ∝ μ exp(-λ·N·A·G(D) - ρ Σ (pᵢ - cᵢ)²)
前の項は全員で引き合いながら音階にそろう制約、後の項は列の並び順の高さ cᵢ にとどまる制約。
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import ensemble, grains, synth
from .melt import shared
from .passage import distance
from .sieve import major_scale

SECONDS = 192.
LOW, HIGH = 40., 94.
PLAYERS = ensemble.PLAYERS
TICK = .1                              # 音高を動かす間隔（秒）
HOME = np.linspace(43, 91, PLAYERS)    # 列の左から右へ、低い音から高い音
FREE = 7 / 24                          # 制約がないときの d² の平均
FIRST = major_scale(0).points(int(LOW), int(HIGH)).astype(float)
LAST = major_scale(6).points(int(LOW), int(HIGH) + 1).astype(float)
SLIDE = (128., 142.)

# 作曲家が決める曲線。(秒, 値) の折れ線で、あいだは直線でつなぐ。
CURVES = {
    # 音階への制約 λ（2を底とする対数）。ゆっくり強め、最後に弱める。
    "scale": [(0, -3), (42, -1), (80, 6), (150, 6), (174, -3), (192, -3)],
    # 列の並び順の高さにとどまる制約 ρ。
    "place": [(0, 0), (72, 0), (84, .15), (158, .15), (172, 0), (192, 0)],
    # 奏者の一打が音になる割合。音の密度への制約。
    "density": [(0, 0), (26, 0), (46, .15), (76, .2), (96, .32), (122, .6), (142, .8), (152, .8), (166, .22), (178, .08), (184, 0), (192, 0)],
    "loud": [(0, .5), (46, .6), (80, .7), (122, .85), (128, .7), (142, 1), (152, 1), (170, .6), (192, .4)],
    # 一音の余韻（秒）。雲では長く、拍がそろうほど短い。
    "ring": [(0, 1.2), (70, 1.1), (96, .5), (128, .35), (142, .5), (156, .6), (170, 1.3), (192, 1.6)],
    # 粒の雲の音量と、粒の結びつきが続く時間（秒）。
    "grain": [(0, 0), (4, .8), (40, 1), (56, .6), (78, 0), (150, 0), (166, .6), (180, .7), (191, 0), (192, 0)],
    "link": [(0, 0), (12, 0), (26, .05), (46, .5), (152, .5), (166, .2), (178, .05), (184, 0), (192, 0)],
}
# だれを聞くか：(始まりの秒, 左右に聞く人数)
REACH = [(0, 0), (76, 1), (88, 2), (97, 4), (104, 8), (111, 16), (118, 45), (156, 4), (162, 1), (168, 0)]


def curve(name, t):
    return np.interp(t, *zip(*CURVES[name]))


def reach_at(t):
    return next(r for start, r in reversed(REACH) if t >= start)


def targets(pitch):
    """滑る先。嬰ヘ長調の音のうち、いまの音より少しだけ高いもの。"""
    return np.array([LAST[LAST > p + .4].min() if (LAST > p + .4).any() else LAST.max() for p in pitch])


def pitch_paths(rng, sweeps=4):
    """(刻み, 奏者) の音高。"""
    x = rng.uniform(LOW, HIGH, PLAYERS)
    out, scale, full = [], FIRST, PLAYERS * FREE
    start = goal = None
    for t in np.arange(0, SECONDS, TICK):
        if SLIDE[0] <= t < SLIDE[1]:
            if start is None:
                start, goal = x.copy(), targets(x)
            u = (t - SLIDE[0]) / (SLIDE[1] - SLIDE[0])
            x = start + u * (goal - start)
            out.append(x.copy())
            continue
        if goal is not None:
            x, scale, goal = goal.copy(), LAST, None
        lam, rho = 2 ** curve("scale", t), curve("place", t)
        d2 = distance(x, scale) ** 2
        total = d2.sum()
        for _ in range(sweeps * PLAYERS):
            i, kind = rng.integers(PLAYERS), rng.random()
            width = .5 / np.sqrt(1 + 2 * lam) if kind < .5 else 3.
            new = x[i] + rng.normal(0, width) if kind < .8 else rng.uniform(LOW, HIGH)
            if not LOW <= new <= HIGH:
                continue
            e = np.abs(scale - new).min() ** 2
            cost = lam * full * (shared((total - d2[i] + e) / full) - shared(total / full))
            cost += rho * ((new - HOME[i]) ** 2 - (x[i] - HOME[i]) ** 2)
            if cost <= 0 or rng.random() < np.exp(-cost):
                total += e - d2[i]
                x[i], d2[i] = new, e
        out.append(x.copy())
    return np.array(out)


def beats(rng):
    """拍の位置。(時刻, 奏者)"""
    return ensemble.play([reach_at(t) for t in np.arange(0, SECONDS, ensemble.STEP)], rng)[:, 0]


def compose(seed=2026):
    """奏者の音 (時刻, 奏者, 音高, 大きさ, 余韻) の列と、途中の量を返す。"""
    seeds = np.random.SeedSequence(seed).spawn(3)
    paths, x = pitch_paths(np.random.default_rng(seeds[0])), beats(np.random.default_rng(seeds[1]))
    rng = np.random.default_rng(seeds[2])
    # 列の右の三分の一（高い音）は、一拍に二度打つ。
    double = np.arange(PLAYERS) >= 2 * PLAYERS // 3
    at, who = ensemble.taps(x * np.where(double, 2, 1))
    keep = rng.random(len(at)) < curve("density", at) * np.where(double[who], .6, 1)
    at, who = at[keep], who[keep]
    pitch = paths[np.minimum((at / TICK).astype(int), len(paths) - 1), who]
    loud = curve("loud", at) * rng.uniform(.55, 1, len(at))
    return np.column_stack([at, who, pitch, loud, curve("ring", at)]), paths, x


GRAIN_BLOCK = 4.


def grain_block(args):
    """4秒ぶんの粒 (時刻, 音高, 大きさ)。どの4秒も、音高は音域に均等。"""
    start, seed = args
    rng = np.random.default_rng([seed, int(start)])
    at, pitch = grains.bag(rng, GRAIN_BLOCK)
    memory = float(curve("link", start + GRAIN_BLOCK / 2))
    strength = grains.strength_for_memory(round(memory, 3)) if memory > .004 else 0
    return np.column_stack([start + at, grains.arrange(pitch, strength, rng), curve("grain", start + at)])


def grain_layer(seed=2026):
    starts = [s for s in np.arange(0, SECONDS, GRAIN_BLOCK)
              if curve("grain", np.linspace(s, s + GRAIN_BLOCK, 9)).max() > 0]
    with ProcessPoolExecutor() as pool:
        return np.vstack(list(pool.map(grain_block, [(s, seed) for s in starts])))


def note(pitch, ring):
    """はじいた弦に似た一音。ring 秒で約 1/e に弱まる。"""
    f = 440 * 2 ** ((pitch - 69) / 12)
    n = int(min(3.2, 4 * ring + .3) * synth.RATE)
    t = np.arange(n, dtype=np.float32) / synth.RATE
    out = np.zeros(n, np.float32)
    for h in range(1, 11):
        if f * h > 11000:
            break
        out += np.sin(2 * np.pi * f * h * t) * np.exp(-t * (1 / ring + f * h / 900)) / h ** 1.4
    attack = int(.003 * synth.RATE)
    out[:attack] *= np.linspace(0, 1, attack)
    out[-1000:] *= np.linspace(1, 0, 1000)
    return out * 2 ** ((60 - pitch) / 40)


def mix_notes(notes):
    out = np.zeros((2, int((SECONDS + 5) * synth.RATE)), np.float32)
    for at, who, pitch, loud, ring in notes:
        x, i = loud * note(pitch, ring), int(at * synth.RATE)
        pan = (.08 + .84 * who / (PLAYERS - 1)) * np.pi / 2
        out[0, i:i + len(x)] += np.cos(pan) * x
        out[1, i:i + len(x)] += np.sin(pan) * x
    return out


def mix_grains(rows, seed):
    rng = np.random.default_rng(seed)
    out = np.zeros((2, int((SECONDS + 5) * synth.RATE)), np.float32)
    n = int(grains.LENGTH * synth.RATE)
    t, shape = np.arange(n) / synth.RATE, np.sin(np.pi * np.arange(n) / n) ** 2
    for at, pitch, loud in rows:
        f = 440 * 2 ** ((pitch - 69) / 12)
        x = loud * shape * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)) * (440 / f) ** .5
        pan = (.1 + .8 * (pitch - grains.LOW) / (grains.HIGH - grains.LOW)) * np.pi / 2
        i = int(at * synth.RATE)
        out[0, i:i + n] += np.cos(pan) * x
        out[1, i:i + n] += np.sin(pan) * x
    return out


def render(notes, grain_rows, seed=2026, grain_gain=.9):
    with ProcessPoolExecutor() as pool:
        dry = sum(pool.map(mix_notes, [notes[k::8] for k in range(8)]))
    dry += grain_gain * mix_grains(grain_rows, seed)
    ir = synth.room(np.random.default_rng(seed), 2.4)
    size = 2 ** int(np.ceil(np.log2(dry.shape[1] + ir.shape[1])))
    wet = np.fft.irfft(np.fft.rfft(dry, size) * np.fft.rfft(ir, size), size)[:, :dry.shape[1]]
    out = dry + .3 * wet
    end = int(2 * synth.RATE)
    out[:, -end:] *= np.linspace(1, 0, end)
    # いちばん大きい所だけをなめらかに抑える。
    top = np.quantile(np.abs(out), .9995)
    return .85 * np.tanh(out / top)
