import itertools
from math import comb, factorial

import numpy as np
import pytest

from metataxis import Law, fit
from metataxis import gendy, methods as m
from metataxis.sieve import major_scale


def test_blueprint_example():
    """青写真の計算例：ド・レ・ミ・ファ・ソを、レからの外れで制約する。"""
    phi = [1, 0, 1, 2, 3]
    law = Law(phi, 1)
    assert law.p.round(2).tolist() == [.19, .52, .19, .07, .03]
    assert law.freedom == pytest.approx(1.81, abs=.005)
    assert Law(phi, 0).freedom == pytest.approx(2.32, abs=.005)
    assert Law(phi, 3).freedom == pytest.approx(.55, abs=.005)
    assert Law(phi, np.inf).p.tolist() == [0, 1, 0, 0, 0]


def test_law_has_most_freedom_among_equal_means():
    phi = np.array([1, 0, 1, 2, 3.])
    law = fit(phi, .9)
    assert law.means[0] == pytest.approx(.9)
    # 平均と合計を変えない、あらゆる向きへ少し動かすと、自由は必ず減る。
    keep = np.linalg.svd(np.vstack([np.ones(5), phi]))[2][2:]
    for d in np.vstack([keep, -keep]):
        q = law.p + .01 * d
        assert -(q * np.log2(q)).sum() < law.freedom


def test_unreachable_mean_is_an_error():
    with pytest.raises(RuntimeError):
        fit([0, 1, 2], 5)


def test_density_gives_geometric_gaps_and_poisson_counts():
    x, law = m.density_law(10, m.density_strength(3, 10))
    n = x.sum(1)
    assert [law.p[n == k].sum() for k in range(11)] == pytest.approx(
        [comb(10, k) * .3 ** k * .7 ** (10 - k) for k in range(11)])
    first = np.where(n > 0, x.argmax(1), 10)
    assert [law.p[first == k].sum() for k in range(5)] == pytest.approx([.3 * .7 ** k for k in range(5)])
    # 区切りを細かくした極限がポアソン分布（指数 -λN が確率を p^N (1-p)^(n-N) にすることは上で確認ずみ）
    p = 3 / 10_000
    for k in range(8):
        assert comb(10_000, k) * p ** k * (1 - p) ** (10_000 - k) == pytest.approx(
            np.exp(-3) * 3 ** k / factorial(k), abs=1e-3)


def test_speed_fit_from_mean_square_is_gaussian():
    a, v = 2., np.linspace(-15, 15, 3001)
    law = fit(v ** 2, a ** 2 / 2)
    assert law.strength[0] == pytest.approx(1 / a ** 2, rel=1e-6)
    assert law.p / (v[1] - v[0]) == pytest.approx(np.exp(-v ** 2 / a ** 2) / (a * np.sqrt(np.pi)), abs=1e-8)


def test_pair_frequencies_give_the_markov_chain():
    p = (m.ANALOGIQUE_A / m.ANALOGIQUE_A.sum(0)).T
    x = m.paths(8, 3)
    chain = m.stationary(p)[x[:, 0]] * p[x[:, 0], x[:, 1]] * p[x[:, 1], x[:, 2]]
    phi = m.pair_features(x, 8)
    assert fit(phi, chain @ phi, tol=1e-9).p == pytest.approx(chain, abs=1e-9)


def test_duel_reaches_the_printed_optimum():
    assert m.regret(m.DUEL, m.DUEL_X, m.DUEL_Y) == pytest.approx(0, abs=1e-12)
    for s in (1, 10, 100, 1000):
        x, y = m.equilibrium(m.DUEL, s)
        assert m.regret(m.DUEL, x, y) <= 2 * np.log(6) / s
    assert x == pytest.approx(m.DUEL_X, abs=.005)
    assert y == pytest.approx(m.DUEL_Y, abs=.005)


def test_sieve_allows_only_the_major_scale():
    assert major_scale().points(0, 11).tolist() == [0, 2, 4, 5, 7, 9, 11]
    law = m.allowed_law(range(12), major_scale())
    assert law.p[law.p > 0] == pytest.approx(1 / 7)
    soft = m.allowed_law(range(12), major_scale(), 3)
    assert soft.means[0] == pytest.approx(5 * np.exp(-3) / (7 + 5 * np.exp(-3)))


def test_rules_leave_one_path_per_beginning():
    table = m.cube_table()
    assert all(sorted(row) == list(range(24)) for row in table)
    x = m.paths(24, 4)                       # 例の規則：次の回転 = 直前の二つの積
    breaks = sum((x[:, t + 2] != table[x[:, t + 1], x[:, t]]).astype(int) for t in range(2))
    assert m.rule_law(x, breaks, np.inf).freedom == pytest.approx(2 * np.log2(24))
    assert m.rule_law(x, breaks, 2).p[breaks == 0].sum() == pytest.approx((1 + 23 * np.exp(-2)) ** -2)

    rule = m.automaton_table(4, 90)
    x = m.paths(16, 3)
    breaks = sum((x[:, t + 1] != rule[x[:, t]]).astype(int) for t in range(2))
    assert m.rule_law(x, breaks, np.inf).freedom == pytest.approx(4)


def test_gendy_path_is_the_formula_seen_through_the_walls():
    """ξ の列に一つの制約を置いた式を、壁の跳ね返りに通すと、GENDY3 の歩みの分布と一致する。"""
    width, heights, xi = 2, 7, np.arange(-3, 4)
    steps = np.array(list(itertools.product(xi, repeat=4)))
    law = Law(np.abs(steps).sum(1), .7)
    n = 2 * width + 1
    # 歩幅は、壁のない所を歩かせて最後にまとめて折り返す。高さは、歩幅の列から一通りに決まる。
    free_e = width + np.cumsum(steps, 1)
    e = gendy.fold(free_e, n) - width
    height, h = [], np.full(len(e), 3)
    for t in range(4):
        h = gendy.fold(h + e[:, t], heights)
        height.append(h)
    height = np.stack(height, 1)
    seen = {}
    for a, b, p in zip(e.tolist(), height.tolist(), law.p):
        seen[tuple(a + b)] = seen.get(tuple(a + b), 0) + p
    # 手順どおり、一歩ごとに跳ね返らせる。
    q = Law(np.abs(xi), .7).p
    walk = {((), (), width, 3): 1.}
    for _ in range(4):
        new = {}
        for (es, hs, i, h), p in walk.items():
            for d, w in zip(xi, q):
                j = int(gendy.fold(i + d, n))
                k = int(gendy.fold(h + j - width, heights))
                key = (es + (j - width,), hs + (k,), j, k)
                new[key] = new.get(key, 0) + p * w
        walk = new
    walked = {k[0] + k[1]: v for k, v in walk.items()}
    assert walked.keys() == seen.keys()
    assert all(walked[k] == pytest.approx(seen[k]) for k in seen)


def test_gendy_height_is_not_uniform_unless_the_step_turns():
    xi, q = gendy.noise(1., 8)
    plain = gendy.stationary_height(40, 4, xi, q)
    assert plain.sum(1) == pytest.approx(1 / 9)                       # 歩幅は一様
    assert plain.sum(0)[0] * 40 > 4 and plain.sum(0)[20] * 40 < .5    # 高さは壁ぎわに寄る
    turned = gendy.stationary_height(40, 4, xi, q, turn=True)
    assert turned == pytest.approx(1 / 360)


def test_narrower_walls_leave_less_freedom():
    xi, q = gendy.noise(1., 8)
    rates = [gendy.freedom_rate(w, xi, q) for w in range(9)]
    assert rates[0] == pytest.approx(0)
    assert (np.diff(rates) > 0).all()
