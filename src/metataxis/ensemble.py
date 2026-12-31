"""指揮者のいない合奏。46人が一列に並び、それぞれが聞こえる範囲の人の拍に合わせようとする。

奏者 i は、次のごく短い時間に拍をどれだけ進めるか（Δ）を、自分の式で選ぶ。
    P(Δ) ∝ μ(Δ) exp(λ F Δ)
μ は「自分のテンポで、少し揺れながら進む」という、だれにも縛られない進み方。F は聞こえる人たちの拍の
ずれで、制約するのは「ずれを埋める向きに進むこと」（φ = -FΔ）。μ がガウス分布なので、答えは
平均が λ F だけずれた（揺れの分散を掛けた）ガウス分布になる。
"""
import numpy as np

from .sieve import major_scale
from .synth import RATE, pluck, room

PLAYERS = 46
TEMPO = 1.6                            # 1秒あたりの拍（毎分96拍）
OWN = .03                              # 奏者ごとのテンポの違い（標準偏差、比）
WOBBLE = .035                          # 1秒間に拍が揺れる幅（標準偏差、拍）
PULL = 1.2                             # 聞こえたずれを埋める速さ（1秒あたり）。λ = PULL / WOBBLE²
STEP = .02


def hearing(reach, players=PLAYERS):
    """左右 reach 人ずつを、同じ重みで聞く。重みの合計は、聞く人数によらず1。"""
    gap = np.abs(np.subtract.outer(np.arange(players), np.arange(players)))
    w = ((gap > 0) & (gap <= reach)).astype(float)
    return w / np.maximum(w.sum(1, keepdims=True), 1)


def play(reaches, rng, runs=1, pull=PULL, own=OWN):
    """reaches は時刻ごとの聞く範囲。(時刻, 組, 奏者) の拍の位置を返す。"""
    tempo = TEMPO * (1 + own * rng.normal(size=(runs, PLAYERS)))
    x = rng.random((runs, PLAYERS))
    maps = {r: hearing(r) for r in set(reaches)}
    out = np.empty((len(reaches), runs, PLAYERS))
    for t, r in enumerate(reaches):
        out[t] = x
        z = np.exp(2j * np.pi * x)
        gap = np.imag((z @ maps[r].T) * z.conj()) / (2 * np.pi)      # 聞こえる人たちとのずれ
        x = x + (tempo + pull * gap) * STEP + WOBBLE * np.sqrt(STEP) * rng.normal(size=x.shape)
    return out


def together(x):
    """全員の拍のそろい具合。0 がばらばら、1 が完全にそろう。"""
    return np.abs(np.exp(2j * np.pi * x).mean(-1))


def beside(x):
    """隣どうしの拍のそろい具合。"""
    return np.cos(2 * np.pi * np.diff(x, axis=-1)).mean(-1)


# (聞く範囲, 秒数)。強さは最初から最後まで変えず、だれを聞くかだけを変える。
WIDENING = [(0, 8), (1, 12), (2, 10), (4, 10), (8, 10), (16, 10), (45, 12)]
NEIGHBOURS = [(0, 8), (1, 64)]


def timeline(plan):
    return [r for r, seconds in plan for _ in range(round(seconds / STEP))]


def taps(x):
    """拍の位置が整数をまたぐ時刻。(時刻, 奏者) を時刻の順に返す。"""
    beat = np.floor(np.maximum.accumulate(x, 0))
    t, who = np.nonzero(np.diff(beat, axis=0))
    part = (beat[t + 1, who] - x[t, who]) / (x[t + 1, who] - x[t, who])
    at = (t + part) * STEP
    order = np.argsort(at)
    return at[order], who[order]


# 列の左から右へ低い音から高い音。長音階のふるいを否定した五音音階を、隣り合う二人ずつで分ける。
PITCHES = np.repeat((~major_scale()).points(42, 97)[:PLAYERS // 2], 2)


def render(at, who, seconds, seed=0):
    """奏者は列の順に、左から右へ並んで聞こえる。"""
    n = int((seconds + 2.5) * RATE)
    dry = np.zeros((2, n))
    size = int(.6 * RATE)
    fade = np.linspace(1, 0, size) ** 2
    notes = {p: pluck(p, 1.)[:size] * fade * 2 ** ((60 - p) / 36) for p in set(PITCHES)}
    for t, i in zip(at, who):
        pan = (.08 + .84 * i / (PLAYERS - 1)) * np.pi / 2
        k = int(t * RATE)
        x = notes[PITCHES[i]]
        dry[0, k:k + size] += np.cos(pan) * x
        dry[1, k:k + size] += np.sin(pan) * x
    ir = room(np.random.default_rng(seed), 1.2)
    m = 2 ** int(np.ceil(np.log2(n + ir.shape[1])))
    wet = np.fft.irfft(np.fft.rfft(dry, m) * np.fft.rfft(ir, m), m)[:, :n]
    return dry + .22 * wet

