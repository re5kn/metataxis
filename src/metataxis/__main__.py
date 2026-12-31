"""python -m metataxis check          六つの手法と GENDY3 の数値を表示する
python -m metataxis melt [out]     溶ける音階の音と、描画用のデータを書き出す
python -m metataxis passage [out]  音階から別の音階へ移る四つの道の音とデータを書き出す
python -m metataxis grains [out]   粒の結びつきの聞き比べ（12問）の音とデータを書き出す
python -m metataxis scenes [out]   場面の並べ方だけが違う六つの曲とデータを書き出す
python -m metataxis ensemble [out] 指揮者のいない合奏の音とデータを書き出す
python -m metataxis syntaxis [out] 一曲『Syntaxis』の音とデータを書き出す"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import ensemble, gendy, grains, melt, methods, passage, scenes, syntaxis, synth
from .law import fit


def check():
    print("1 密度：平均5音。区切りを細かくしたときの、ポアソン分布との差の上限 5²/n")
    for n in (10, 100, 1000):
        print(f"   区切り {n:4d}  強さ {methods.density_strength(5, n):.3f}  差 ≤ {min(1, 25 / n):.3f}")

    a = 3.88
    v = np.linspace(-40, 40, 8001)
    law = methods.speed_law(v, a)
    print(f"2 速さ：a={a}  強さ {1 / a ** 2:.4f}  2乗平均 {law.means[0]:.4f}（a²/2 = {a * a / 2:.4f}）")

    p = (methods.ANALOGIQUE_A / methods.ANALOGIQUE_A.sum(0)).T
    x = methods.paths(8, 3)
    phi = methods.pair_features(x, 8)
    chain = methods.stationary(p)[x[:, 0]] * p[x[:, 0], x[:, 1]] * p[x[:, 1], x[:, 2]]
    got = fit(phi, chain @ phi, tol=1e-9)
    print(f"3 『類似A』：組の割合だけから求めた式と、マルコフ連鎖との最大差 {np.abs(got.p - chain).max():.1e}")

    print("4 『決闘』：X の手の割合（56分の）")
    for s in (0, 1, 10, 100, 1000):
        px, py = methods.equilibrium(methods.DUEL, s)
        print(f"   強さ {s:4d}  {np.array2string(px * 56, precision=1, floatmode='fixed')}  均衡からの隔たり {methods.regret(methods.DUEL, px, py):.4f}")
    print(f"   原著の最適 {(methods.DUEL_X * 56).round().astype(int)}")

    pts = np.arange(12)
    for s in (0, 2, 8, np.inf):
        q = methods.allowed_law(pts, methods.major_scale(), s)
        print(f"5 長音階：強さ {s:>4}  音階の外に出る確率 {q.means[0]:.4f}  自由 {q.freedom:.3f}")
    for s in (0, 2, 8, np.inf):
        print(f"6 立方体の回転：強さ {s:>4}  一歩ごとに規則に従う確率 {1 / (1 + 23 * np.exp(-s)):.4f}")

    print("7 『GENDY3』：歩幅の壁と、一歩の自由、折れ点の高さの偏り（1 なら一様）")
    xi, q = gendy.noise(1., 8)
    for w in (0, 1, 2, 4, 8):
        rate = gendy.freedom_rate(w, xi, q)
        h = gendy.stationary_height(40, w, xi, q).sum(0) * 40 if w else None
        print(f"   壁 ±{w}  自由 {abs(rate):.3f}" + (f"  端 {h[0]:.2f}  中央 {h[20]:.2f}" if w else "  歩幅が動かない"))


def write(out, names, scores, lengths):
    """音量をすべてそろえて書き出す。"""
    with ProcessPoolExecutor() as pool:
        sounds = list(pool.map(synth.render, scores, lengths))
    for name, x in zip(names, synth.level(sounds)):
        synth.save(out / f"{name}.wav", x)


CLIPS = [1, 6, 14, 24, 36, None]       # 外れの平均（セント）。None は制約なし


def make(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ens = melt.Ensemble()
    data = {"crossover": melt.crossover(), "turning": ens.turning_point(), "scale": melt.SCALE.tolist()}
    names, scores, lengths = [], [], []
    for name, energy in (("alone", melt.alone), ("shared", melt.shared)):
        score = melt.melting_score(energy)
        data[name] = [[round(float(t), 3), round(float(p), 3)] for t, p, _ in score]
        names.append(f"melt-{name}")
        scores.append(score)
        lengths.append(melt.SECONDS)
    data["clips"] = []
    for i, c in enumerate(CLIPS):
        s = 0. if c is None else melt.strength_for(c)
        score = melt.still_score(s, 7, seed=33)
        dev = float(100 * melt.deviation(score[:, 1]).mean())
        data["clips"].append({"strength": round(s, 3),
                              "expected": round(melt.cents(s), 1), "heard": round(dev, 1)})
        names.append(f"clip-{i}")
        scores.append(score)
        lengths.append(7)
    write(out, names, scores, lengths)
    (out / "melt.json").write_text(json.dumps(data, ensure_ascii=False))
    print(json.dumps({k: data[k] for k in ("crossover", "turning", "clips")}, ensure_ascii=False, indent=1))


TAKES = [1955, 1963, 1991]             # 聞き比べに使う三組の偶然


def make_passages(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pairs = [(name, take) for name in passage.PATHS for take in range(len(TAKES))]
    scores = [passage.passage_score(name, TAKES[take]) for name, take in pairs]
    write(out, [f"{name}-{take}" for name, take in pairs], scores, [passage.SECONDS] * len(pairs))
    data = {"first": passage.FIRST.tolist(), "last": passage.LAST.tolist()}
    for (name, take), score in zip(pairs, scores):
        if take == 0:
            data[name] = [[round(float(t), 3), round(float(p), 3)] for t, p, _ in score]
    (out / "passage.json").write_text(json.dumps(data))


MEMORIES = [.025, .05, .2]             # 結びつきが続く時間（秒）。粒の階の目安 1/20 秒の前後


def quiz_round(args):
    """同じ粒と時刻でつくった三つの雲。最初の一つだけに結びつきがある。"""
    number, strength = args
    rng = np.random.default_rng([1959, number])
    at, pitch = grains.bag(rng)
    phases = {p: rng.uniform(0, 2 * np.pi) for p in pitch}
    orders = [grains.arrange(pitch, s, rng) for s in (strength, 0, 0)]
    return at, orders, [grains.render(at, o, phases) for o in orders]


def make_grains(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    strengths = [grains.strength_for_memory(m) for m in MEMORIES]
    rounds = [(4 * k + i, s) for k, s in enumerate(strengths) for i in range(4)]
    with ProcessPoolExecutor() as pool:
        made = list(pool.map(quiz_round, rounds))
    sounds = synth.level([np.stack([x, x]) for _, _, xs in made for x in xs])
    for i, x in enumerate(sounds):
        synth.save(out / f"grain-{i // 3}-{i % 3}.wav", x)
    at, plain = made[0][0], made[0][1][1]
    maps = [("0", at, plain)] + [(str(m), made[4 * k][0], made[4 * k][1][0]) for k, m in enumerate(MEMORIES)]
    data = {"rounds": [m for m in MEMORIES for _ in range(4)],
            "links": [[m, *grains.link(s)] for m, s in zip(MEMORIES, strengths)],
            "strengths": strengths,
            "maps": {k: [[round(float(t), 3), round(float(p), 2)] for t, p in zip(a, o)] for k, a, o in maps}}
    (out / "grains.json").write_text(json.dumps(data))
    print(data["links"], data["strengths"])


def make_scenes(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sounds = scenes.palette()
    orders = [scenes.arrange(s, np.random.default_rng([1960, i])) for i, s in enumerate(scenes.STRENGTHS)]
    pieces = [np.stack([x, x]) for x in (scenes.render(o, sounds) for o in orders)]
    for i, x in enumerate(synth.level(pieces)):
        synth.save(out / f"scenes-{i}.wav", x)
    values = [scenes.spread(s) for s in scenes.STRENGTHS]
    score = scenes.best_score(values, np.random.default_rng(0))
    data = {"strengths": scenes.STRENGTHS, "orders": [o.tolist() for o in orders],
            "breaks": [scenes.breaks(o) for o in orders],
            "expected": [round(float(v.mean()), 1) for v in values],
            "spread": [round(float(v.std()), 1) for v in values],
            "best": [round(float(score.mean()), 1), round(float((score >= 13).mean()), 2)]}
    (out / "scenes.json").write_text(json.dumps(data))
    print(json.dumps(data))


def make_ensemble(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data, sounds = {}, []
    for name, plan in (("widening", ensemble.WIDENING), ("neighbours", ensemble.NEIGHBOURS)):
        x = ensemble.play(ensemble.timeline(plan), np.random.default_rng(46))[:, 0]
        at, who = ensemble.taps(x)
        sounds.append(ensemble.render(at, who, sum(s for _, s in plan)))
        data[name] = {"plan": plan, "taps": [[round(float(t), 3), int(i)] for t, i in zip(at, who)],
                      "together": ensemble.together(x)[::25].round(3).tolist()}
    for name, x in zip(data, synth.level(sounds)):
        synth.save(out / f"ensemble-{name}.wav", x)
    (out / "ensemble.json").write_text(json.dumps(data))
    for name, d in data.items():
        print(name, len(d["taps"]), d["together"][::8])


def make_syntaxis(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    notes, paths, x = syntaxis.compose()
    rows = syntaxis.grain_layer()
    synth.save(out / "syntaxis.wav", syntaxis.render(notes, rows))
    off = np.minimum(syntaxis.distance(notes[:, 2], syntaxis.FIRST), syntaxis.distance(notes[:, 2], syntaxis.LAST))
    every = round(.5 / ensemble.STEP)
    data = {
        # 音：時刻（1/100秒）、音高（1/10半音）、大きさ（1/10）、外れ（セント）
        "notes": np.column_stack([notes[:, 0] * 100, notes[:, 2] * 10, notes[:, 3] * 10, off * 100]).round().astype(int).ravel().tolist(),
        # 粒：時刻（1/100秒）、音高（1/10半音）、大きさ（1/10）
        "grains": (rows * [100, 10, 10]).round().astype(int).ravel().tolist(),
        "together": ensemble.together(x)[::every].round(2).tolist(),
        "off": np.minimum(syntaxis.distance(paths, syntaxis.FIRST), syntaxis.distance(paths, syntaxis.LAST)).mean(1)[::5].round(3).tolist(),
        "link": [round(float(syntaxis.curve("link", t)), 3) for t in np.arange(0, syntaxis.SECONDS, .5)],
        "reach": syntaxis.REACH}
    (out / "syntaxis.json").write_text(json.dumps(data, separators=(",", ":")))
    print(len(notes), "音", len(rows), "粒")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["check"]:
        check()
    elif args[:1] == ["melt"]:
        make(args[1] if len(args) > 1 else "out")
    elif args[:1] == ["passage"]:
        make_passages(args[1] if len(args) > 1 else "out")
    elif args[:1] == ["grains"]:
        make_grains(args[1] if len(args) > 1 else "out")
    elif args[:1] == ["scenes"]:
        make_scenes(args[1] if len(args) > 1 else "out")
    elif args[:1] == ["ensemble"]:
        make_ensemble(args[1] if len(args) > 1 else "out")
    elif args[:1] == ["syntaxis"]:
        make_syntaxis(args[1] if len(args) > 1 else "out")
    else:
        print(__doc__)
