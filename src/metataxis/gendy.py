"""『GENDY3』の折れ点の歩き方（日355〜357ページ）を、格子の上で厳密に計算する。

折れ点の高さ E は歩幅 e だけ動き、その e 自身も偶然 ξ で動く。どちらも壁で跳ね返る。
    e' = 跳ね返り(e + ξ),   E' = 跳ね返り(E + e')
"""
import numpy as np


def fold(k, n):
    """0..n-1 の格子を、両端の壁で跳ね返らせる。"""
    k = np.mod(k, 2 * n)
    return np.where(k < n, k, 2 * n - 1 - k)


def noise(strength, reach):
    """ξ の分布。|ξ| の平均を強さ strength で制約した、中心の式そのもの。"""
    xi = np.arange(-reach, reach + 1)
    w = np.exp(-strength * np.abs(xi))
    return xi, w / w.sum()


def step_kernel(width, xi, q):
    """歩幅 e（2*width+1 通り）の移り方。"""
    n = 2 * width + 1
    k = np.zeros((n, n))
    for i in range(n):
        np.add.at(k[i], fold(i + xi, n), q)
    return k


def stationary_height(heights, width, xi, q, turn=False, tol=1e-13, max_steps=200_000):
    """長く歩かせたときの (e, E) の同時分布。turn=True なら、壁に当たった折れ点の歩幅も向きを変える。"""
    k = step_kernel(width, xi, q)
    n = 2 * width + 1
    cells = heights * n
    e, height = np.divmod(np.arange(cells), heights)
    raw = height + e - width
    if turn:
        e = np.where(np.mod(raw, 2 * heights) < heights, e, n - 1 - e)
    target = e * heights + fold(raw, heights)
    p = np.full((n, heights), 1 / (n * heights))
    for _ in range(max_steps):
        new = np.bincount(target, (k.T @ p).ravel(), cells).reshape(n, heights)
        if np.abs(new - p).sum() < tol:
            return new
        p = (new + p) / 2          # 周期で振動しないよう、半分ずつ動かす（行き先は同じ）
    raise RuntimeError("定常分布に収束しませんでした")


def freedom_rate(width, xi, q):
    """一歩あたりの自由（ビット）。歩幅の壁を狭めると減り、width=0 で 0 になる。"""
    k = step_kernel(width, xi, q)
    logs = np.log2(k, out=np.zeros_like(k), where=k > 0)
    return float(-(k * logs).sum() / len(k))    # e の定常分布は一様
