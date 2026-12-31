"""クセナキスの六つの手法を、中心の式に制約を入れて組み立てる。証明は docs/derivations.md。"""
import itertools

import numpy as np

from .law import Law
from .sieve import major_scale

# 『類似A』の移り方の表（日110、仏110ページ）。列が「いま」、行が「次」のスクリーン A〜H。
ANALOGIQUE_A = np.array([
    [.021, .357, .084, .189, .165, .204, .408, .096],
    [.084, .089, .076, .126, .150, .136, .072, .144],
    [.084, .323, .021, .126, .150, .036, .272, .144],
    [.336, .081, .019, .084, .135, .024, .048, .216],
    [.019, .063, .336, .171, .110, .306, .102, .064],
    [.076, .016, .304, .114, .100, .204, .018, .096],
    [.076, .057, .084, .114, .100, .054, .068, .096],
    [.304, .014, .076, .076, .090, .036, .012, .144]])

# 『決闘』の得点表と、クセナキスが載せた最適な手の割合（仏147ページ）。行が X、列が Y。
DUEL = np.array([
    [2, 3, 4, 2, 3, 2],
    [3, 2, 2, 2, 3, 2],
    [4, 2, 1, 5, 3, 1],
    [2, 4, 4, 2, 2, 2],
    [3, 2, 3, 3, 2, 2],
    [2, 2, 1, 2, 2, 4]], float)
DUEL_X = np.array([14, 6, 6, 6, 8, 16]) / 56
DUEL_Y = np.array([19, 7, 6, 1, 7, 16]) / 56


# 1 密度
def density_law(cells, strength):
    """時間を cells 個に区切り、各区切りに音が「ある・ない」。制約するのは音の数。"""
    x = np.array(list(itertools.product([0, 1], repeat=cells)))
    return x, Law(x.sum(1), strength)


def density_strength(mean_count, cells):
    """平均の音数を mean_count にする強さ。"""
    return np.log(cells / mean_count - 1)


# 2 速さ
def speed_law(v, temperature):
    """速さの2乗を、強さ 1/a² で制約する（a は『ピソプラクタ』の「温度」）。"""
    return Law(np.asarray(v) ** 2, 1 / temperature ** 2)


# 3 スクリーンの連なり
def paths(states, length):
    return np.array(list(itertools.product(range(states), repeat=length)))


def pair_features(x, states):
    """最初の状態と、隣り合う組 (i, j) の回数。"""
    first = np.eye(states)[x[:, 0]]
    pairs = np.zeros((len(x), states * states))
    for a, b in zip(x[:, :-1].T, x[:, 1:].T):
        pairs[np.arange(len(x)), a * states + b] += 1
    return np.hstack([first, pairs])


def stationary(p):
    """p[i, j] は i から j へ移る確率。長く続けたときの割合を返す。"""
    n = len(p)
    a = np.vstack([p.T - np.eye(n), np.ones(n)])
    return np.linalg.lstsq(a, np.r_[np.zeros(n), 1], rcond=None)[0]


# 4 ゲーム
def replies(scores, x, y, strength):
    """相手の割合を知ったうえで、得点を強さ strength で求める二人の手の割合。"""
    return Law(-(scores @ y), strength).p, Law(x @ scores, strength).p


def equilibrium(scores, strength, tol=1e-12):
    """互いへの答えが動かなくなる割合。弱い制約から少しずつ強めて解く。"""
    m, n = scores.shape
    x, y = np.full(m, 1 / m), np.full(n, 1 / n)
    stages = np.r_[np.geomspace(min(.1, strength), strength, 60)] if strength else [0.]
    for lam in stages:
        for _ in range(100):
            rx, ry = replies(scores, x, y, lam)
            gap = np.r_[rx - x, ry - y]
            if np.abs(gap).max() < tol:
                break
            jx = lam * (np.diag(rx) - np.outer(rx, rx)) @ scores
            jy = -lam * (np.diag(ry) - np.outer(ry, ry)) @ scores.T
            jac = np.block([[np.eye(m), -jx], [-jy, np.eye(n)]])
            step, size = np.linalg.solve(jac, gap), 1.0
            while size > 1e-8:
                nx, ny = x + size * step[:m], y + size * step[m:]
                if min(nx.min(), ny.min()) > 0:
                    a, b = replies(scores, nx, ny, lam)
                    if np.abs(np.r_[a - nx, b - ny]).max() < np.abs(gap).max():
                        break
                size /= 2
            x, y = nx / nx.sum(), ny / ny.sum()
        else:
            raise RuntimeError("均衡に収束しませんでした")
    return x, y


def regret(scores, x, y):
    """二人が手を変えて得られる点の合計。0 ならゲーム理論の均衡。"""
    return float((scores @ y).max() - (x @ scores).min())


# 5 使ってよい音
def allowed_law(points, allowed, strength=np.inf, mu=None):
    return Law([0 if p in allowed else 1 for p in points], strength, mu)


# 6 次への移り方
def cube_rotations():
    """立方体の回転24通り（行列式が 1 の符号つき置換行列）。"""
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            m = np.zeros((3, 3), int)
            m[range(3), perm] = signs
            if round(np.linalg.det(m)) == 1:
                out.append(m)
    return out


def cube_table():
    """table[a, b] は、回転 a と b の積の番号。"""
    g = cube_rotations()
    index = {m.tobytes(): i for i, m in enumerate(g)}
    return np.array([[index[(a @ b).tobytes()] for b in g] for a in g])


def automaton_table(width, rule):
    """幅 width の輪の上の、2状態・3近傍のセル・オートマトン。"""
    table = []
    for s in range(2 ** width):
        c = [(s >> i) & 1 for i in range(width)]
        table.append(sum(
            ((rule >> (4 * c[(i + 1) % width] + 2 * c[i] + c[i - 1])) & 1) << i
            for i in range(width)))
    return np.array(table)


def rule_law(x, breaks, strength):
    """breaks は、規則に反した移り方の回数。"""
    return Law(breaks, strength)
