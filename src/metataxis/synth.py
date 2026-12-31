"""音の列を、はじいた弦に似た音でステレオの WAV にする。音色は音高だけで決まり、強さ λ には関わらない。"""
import wave

import numpy as np

RATE = 44100


def pluck(pitch, loud):
    f = 440 * 2 ** ((pitch - 69) / 12)
    n = int(2.4 * RATE)
    t = np.arange(n) / RATE
    out = np.zeros(n)
    for h in range(1, 13):
        if f * h > 12000:
            break
        out += np.sin(2 * np.pi * f * h * t) * np.exp(-t * (1.5 + f * h / 700)) / h ** 1.5
    attack = int(.004 * RATE)
    out[:attack] *= np.linspace(0, 1, attack)
    release = int(.2 * RATE)
    out[-release:] *= np.linspace(1, 0, release)
    return loud * out


def room(rng, seconds=1.8):
    t = np.arange(int(seconds * RATE)) / RATE
    ir = rng.normal(size=(2, len(t))) * np.exp(-t * 4.2)
    # 高い音ほど早く消えるように、軽くならす。
    ir = np.apply_along_axis(lambda x: np.convolve(x, np.ones(6) / 6, "same"), 1, ir)
    return ir / np.sqrt((ir ** 2).sum(1, keepdims=True))


def render(score, seconds, seed=0):
    rng = np.random.default_rng(seed)
    n = int((seconds + 3.5) * RATE)
    dry = np.zeros((2, n))
    for at, pitch, _ in score:
        x = pluck(pitch, rng.uniform(.45, 1))
        pan = rng.uniform(.15, .85) * np.pi / 2
        i = int(at * RATE)
        x = x[:n - i]
        dry[:, i:i + len(x)] += np.cos(pan) * x, np.sin(pan) * x
    ir = room(rng)
    size = 2 ** int(np.ceil(np.log2(n + ir.shape[1])))
    wet = np.fft.irfft(np.fft.rfft(dry, size) * np.fft.rfft(ir, size), size)[:, :n]
    out = dry + .28 * wet
    fade = int(1.2 * RATE)
    out[:, -fade:] *= np.linspace(1, 0, fade)
    return out


def level(sounds, rms=.11, peak=.89):
    """聞き比べで音量が手がかりにならないよう、すべて同じ大きさ（RMS）にそろえる。"""
    sounds = [x * rms / np.sqrt((x ** 2).mean()) for x in sounds]
    top = max(np.abs(x).max() for x in sounds)
    return [x * min(1, peak / top) for x in sounds]


def save(path, x):
    with wave.open(str(path), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes((np.clip(x.T, -1, 1) * 32767).astype("<i2").tobytes())
