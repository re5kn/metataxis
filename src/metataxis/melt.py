"""音階が溶けて雲になる。音階からの外れの制約を弱めていき、変わり目を計算する。

外れ d は、いちばん近い音階の音までの隔たり（半音単位）。制約するのは d² で、二通りの式を比べる。
  一人ずつ   Σ φ = Σ dᵢ²                     各声部は、ほかの声部と関係なく音階に引かれる
  引き合う   Σ φ = N·A·G(D),  D = 平均(d²)/A   全体が音階にそろっているほど、強く引かれる
A は制約がないときの d² の平均。どちらも P ∝ μ exp(-λΣφ) で、違うのは φ だけ。
"""
import numpy as np

from .law import Law
from .sieve import major_scale

LOW, HIGH = 48, 84                     # C3〜C6
VOICES = 46                            # 『ピソプラクタ』の弦と同じ人数
PULL = 3                               # そろうほど引く力が増す度合い
SCALE = major_scale().points(LOW, HIGH)


def deviation(pitch):
    pitch = np.asarray(pitch, float)
    i = np.clip(np.searchsorted(SCALE, pitch), 1, len(SCALE) - 1)
    return np.minimum(np.abs(pitch - SCALE[i - 1]), np.abs(SCALE[i] - pitch))


GRID = LOW + (np.arange((HIGH - LOW) * 200) + .5) / 200      # 0.5 セントきざみ
D2 = deviation(GRID) ** 2
FREE = D2.mean()


def pitch_law(strength):
    return Law(D2, strength)


def shared(d):
    """引き合う場合の G(D)。弱いところ（D=1）で引く力 G' は 0.05、そろうと 3.85。"""
    return .05 * d + .95 * (1 - (1 - np.clip(d, 0, 1)) ** (PULL + 1))


def alone(d):
    return d


def cents(strength):
    """外れの平均（セント）。"""
    return 100 * float(pitch_law(strength).p @ np.sqrt(D2))


def freedom_slope(strength, h=.05):
    """強さを2倍にしたときに失う自由（ビット）。"""
    a, b = (pitch_law(strength * 2 ** k).freedom for k in (-h, h))
    return (a - b) / (2 * h)


def crossover():
    """一人ずつの場合の変わり目の目安：失う自由が、固まりきった側の値 1/2 の半分になる強さ。"""
    lo, hi = .1, 100.
    for _ in range(40):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if freedom_slope(mid) < .25 else (lo, mid)
    return mid


class Ensemble:
    """N 声部の外れの平均 D の分布を、μ のもとでの場合の数から厳密に求める。"""

    def __init__(self, voices=VOICES, bins=400):
        one = np.histogram(D2, bins=bins, range=(0, 1))[0] / len(D2)
        many = np.ones(1)
        for _ in range(voices):
            many = np.convolve(many, one)
        self.voices = voices
        self.d = (np.arange(len(many)) + voices / 2) / bins / voices / FREE
        self.count = many

    def law(self, energy, strength):
        phi = self.voices * FREE * energy(np.minimum(self.d, 1))
        if energy is alone:
            phi = self.voices * FREE * self.d
        return Law(phi, strength, self.count)

    def share_ordered(self, strength, cut=.5):
        """音階にそろった側（D < cut）にいる確率。"""
        return float(self.law(shared, strength).p[self.d < cut].sum())

    def turning_point(self, lo=.1, hi=100):
        """そろった側とばらけた側が半々になる強さ。"""
        for _ in range(60):
            mid = np.sqrt(lo * hi)
            lo, hi = (lo, mid) if self.share_ordered(mid) > .5 else (mid, hi)
        return mid


def walk(energy, strengths, rng, sweeps):
    """強さを順に変えながら、N 声部の音高を中心の式に従って動かす。各段の音高を返す。"""
    x = rng.choice(SCALE, VOICES).astype(float)
    d2, out = deviation(x) ** 2, []
    total = d2.sum()
    scale = VOICES * FREE
    for lam in strengths:
        for _ in range(int(sweeps * VOICES)):
            i = rng.integers(VOICES)
            if rng.random() < .5:                       # 近くへ少しだけ動く
                new = x[i] + rng.normal(0, .5 / np.sqrt(1 + 2 * lam))
            else:                                       # どこへでも動く
                new = rng.uniform(LOW, HIGH)
            if not LOW <= new <= HIGH:
                continue
            e = float(deviation(new)) ** 2
            cost = lam * scale * (energy((total - d2[i] + e) / scale) - energy(total / scale))
            if cost <= 0 or rng.random() < np.exp(-cost):
                total += e - d2[i]
                x[i], d2[i] = new, e
        out.append(x.copy())
    return np.array(out)


SECONDS, HOLD, STEP, OCTAVES, DENSITY = 30., 3., .1, 5, 9


def schedule():
    """変わり目の 32 倍から 32 分の1 まで、一定の比率で弱める。前後の3秒は動かさない。"""
    t = np.arange(0, SECONDS, STEP)
    u = np.clip((t - HOLD) / (SECONDS - 2 * HOLD), 0, 1)
    return t, 2. ** (OCTAVES * (1 - 2 * u))


def onsets(rng, seconds):
    """音の時刻。平均の密度だけを制約した、ポアソン過程。"""
    return np.sort(rng.uniform(0, seconds, rng.poisson(DENSITY * seconds)))


def melting_score(energy, seed=1955):
    """(時刻, 音高, 強さ λ) の列。時刻と声部の選び方は、どちらの式でも同じ。"""
    t, ratio = schedule()
    lam = ratio * (crossover() if energy is alone else Ensemble().turning_point())
    pitches = walk(energy, lam, np.random.default_rng(seed + 1), sweeps=5)
    rng = np.random.default_rng(seed)
    at = onsets(rng, SECONDS)
    who = rng.integers(VOICES, size=len(at))
    k = np.minimum((at / STEP).astype(int), len(t) - 1)
    return np.column_stack([at, pitches[k, who], lam[k]])


def strength_for(target_cents):
    """外れの平均が target_cents になる強さ。"""
    lo, hi = 1e-6, 1e6
    for _ in range(80):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if cents(mid) > target_cents else (lo, mid)
    return mid


def still_score(strength, seconds, seed):
    """強さを変えない断片。同じ seed なら、使う偶然はどの強さでも同じ。"""
    rng = np.random.default_rng(seed)
    at = onsets(rng, seconds)
    u = rng.random(len(at))
    pitch = np.interp(u, np.cumsum(pitch_law(strength).p), GRID)
    return np.column_stack([at, pitch, np.full(len(at), strength)])
