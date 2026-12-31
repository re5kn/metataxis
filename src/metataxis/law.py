"""中心の式 P(x) = μ(x) exp(-Σ λᵢ φᵢ(x)) / Z を、有限個の並び方の上で計算する。"""
import numpy as np


class Law:
    """phi は (並び方の数, 制約の数) の配列。強さ inf は絶対の規則で、φ が 0 の並び方だけを残す。"""

    def __init__(self, phi, strength, mu=None):
        phi = np.asarray(phi, float)
        self.phi = phi[:, None] if phi.ndim == 1 else phi
        self.strength = np.atleast_1d(np.asarray(strength, float))
        if self.phi.shape[1] != len(self.strength):
            raise ValueError("制約の数と強さの数が違います")
        n = len(self.phi)
        mu = np.full(n, 1 / n) if mu is None else np.asarray(mu, float) / np.sum(mu)

        absolute = np.isinf(self.strength)
        if (self.strength[absolute] < 0).any() or (self.phi[:, absolute] < 0).any():
            raise ValueError("絶対の規則では、強さは正、φ は 0 以上にします")
        allowed = (self.phi[:, absolute] == 0).all(1) & (mu > 0)
        if not allowed.any():
            raise ValueError("絶対の規則を守れる並び方がありません")
        # 緊張 Σλφ。絶対の規則を守る並び方では、その規則の緊張は 0。
        self.tensions = np.where(
            allowed, self.phi[:, ~absolute] @ self.strength[~absolute], np.inf)
        logw = np.full(n, -np.inf)
        logw[allowed] = np.log(mu[allowed]) - self.tensions[allowed]
        top = logw.max()
        w = np.exp(logw - top)
        self.p = w / w.sum()
        self.log_z = top + np.log(w.sum())

    @property
    def means(self):
        """それぞれの制約が量るもの φᵢ の平均。"""
        return self.p @ self.phi

    @property
    def freedom(self):
        """自由（エントロピー、ビット）。"""
        p = self.p[self.p > 0]
        return float(-(p * np.log2(p)).sum())

    @property
    def tension(self):
        """緊張 Σλφ の平均。"""
        seen = self.p > 0
        return float(self.p[seen] @ self.tensions[seen])

    def sample(self, rng, size=None):
        return rng.choice(len(self.p), size=size, p=self.p)


def fit(phi, targets, mu=None, tol=1e-10, max_steps=200):
    """平均 φ が targets になる強さを探す。log Z + λ·targets は凸なので、答えは一つに定まる。"""
    phi = np.asarray(phi, float)
    phi = phi[:, None] if phi.ndim == 1 else phi
    targets = np.atleast_1d(np.asarray(targets, float))
    lam = np.zeros(len(targets))
    law = Law(phi, lam, mu)
    for _ in range(max_steps):
        gap = law.means - targets
        if np.abs(gap).max() < tol:
            return law
        centred = phi - law.means
        # 制約が互いに重なっていると行列が特異になるので、最小ノルムの一歩を使う。
        step = np.linalg.lstsq((centred * law.p[:, None]).T @ centred, gap, rcond=1e-12)[0]
        value, size = law.log_z + lam @ targets, 1.0
        while size > 1e-12:
            trial = lam + size * step
            new = Law(phi, trial, mu)
            if new.log_z + trial @ targets <= value - 1e-4 * size * (gap @ step) + 1e-14:
                break
            size /= 2
        lam, law = trial, new
    raise RuntimeError("この平均に合う強さが見つかりません（届かない平均かもしれません）")
