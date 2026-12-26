"""Numeric primitives for the ratchet, fidelity, and finalize."""

from __future__ import annotations

import contextlib
import functools
import math
import os
import statistics
from itertools import permutations
from typing import Iterator, TypeGuard


@contextlib.contextmanager
def _one_blas_thread() -> Iterator[None]:
    """BLAS and OpenMP thread counts at 1 for the block, then each restored exactly."""
    names = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
    before = {k: os.environ.get(k) for k in names}
    os.environ.update(dict.fromkeys(names, "1"))
    try:
        yield
    finally:
        for k, v in before.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


with _one_blas_thread():  # numpy and scipy start a BLAS thread per core, jittering pinned grades
    import numpy as np
    from scipy.stats import chi2, t

LOWEST = -1e9  # failure sentinel: a score at or below it is not a score
FAITH_MATH_FLOOR = 3  # fewest states a rank test needs (a perfect n=3 rank has p = 1/6)
MIN_SEP = 0.01  # relative noise floor unless the task declares a finer noise_threshold
MEDIAN_SE = 1.253  # standard error of a median per unit of sd/sqrt(n) (normal samples)
TIE_EPS = 1e-12
ALPHA = 0.05  # significance level of every lens
WEALTH_FLOOR = 1e-12  # an e-process wealth never reaches 0, so one bad look cannot end it
PERM_EXACT_MAX_N = 8  # 8! = 40320: exact enumeration stays cheap
PERM_MC_SAMPLES = 20000  # most Monte-Carlo permutations a test draws above the exact cutoff
PERM_MC_MIN = 2000  # fewest, however many pairs resolve
PERM_MC_CELLS = 4 * 10**7  # permutations x resolved pairs a test may spend between the two
PERM_CHUNK_CELLS = 2**21  # permutations x pairs per chunk: memory stays flat as states grow
# Two one-sided e-processes reach T with probability <= 1/T each (Ville): 2/alpha holds the union.
EPROCESS_THRESH = 2.0 / ALPHA
DET_FLOOR = 1e-9  # the noise of a declared-deterministic metric
COLLAPSED_FRAC = 0.02  # a group below 2% of the best group's mean is collapsed
PROMOTE_BAND = 0.02  # a relative gain past this promotes even when two noise SEs are wider
NOISE_CONF = 0.95
N_MIN = 3  # fewest valid reverify samples for a headline result or a CI


def finite(x: object) -> TypeGuard[float]:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def numbers(xs) -> list[float]:
    return [float(x) for x in xs or [] if finite(x)]


def tcrit(alpha: float, k: int, df: float) -> float:
    return float(t.ppf(1 - alpha / (2 * max(1, k)), max(df, 1.0)))


def rel_gap(a: float, b: float) -> float:
    if not (math.isfinite(a) and math.isfinite(b)):
        return 1.0
    m = 0.5 * (abs(a) + abs(b))
    return abs(a - b) / m if m > 0 else 0.0


def mean(x) -> float:
    return float(np.mean(x)) if len(x) else 0.0


def var(x) -> float:
    return float(np.var(x, ddof=1)) if len(x) >= 2 else 0.0


def drop_collapsed(groups: list) -> list:
    """Drop near-zero replicate groups, whose jitter would inflate the run's noise."""
    usable = [g for g in groups if len(g) >= 2]
    means = [mean([x for x in g if x > 0]) if any(x > 0 for x in g) else None for g in usable]
    top = max([m for m in means if m is not None], default=None)
    if top is None or top <= 0:
        return list(groups)
    kept = [g for g, m in zip(usable, means) if m is not None and m >= COLLAPSED_FRAC * top]
    return kept or list(groups)


def measured_noise(
    groups, *, conf: float | None = NOISE_CONF, deterministic: bool = False
) -> float:
    """Relative noise pooled over replicates' log-residuals (chi-square upper bound at `conf`)."""
    ss, df = 0.0, 0
    for runs in groups or []:
        r = [x for x in runs if finite(x) and x > 0]
        if len(r) >= 2:
            lr = [math.log(x) for x in r]
            m = sum(lr) / len(lr)
            ss += sum((z - m) ** 2 for z in lr)
            df += len(r) - 1
    if ss <= 0:  # no replicates (an exact grader needs none), or replicates that agree: exact
        return DET_FLOOR if deterministic or df else 0.0
    denom = float(df) if conf is None else float(chi2.ppf(1.0 - conf, df))
    return math.sqrt(ss / denom) if denom > 0 else 0.0


def resolved_pairs(ys: list[float], noise: float, ns: list[int] | None = None) -> list[tuple]:
    """Index pairs whose reals differ by more than 2*noise*sqrt((1/n_i + 1/n_j) / 2)."""
    n = len(ys)
    if noise <= 0:
        return [
            (i, j)
            for i in range(n)
            for j in range(i + 1, n)
            if ys[i] != ys[j] and rel_gap(ys[i], ys[j]) > MIN_SEP
        ]
    cnt = ns if (ns and len(ns) == n) else [1] * n
    out = []
    for i in range(n):
        for j in range(i + 1, n):
            if ys[i] == ys[j]:
                continue
            se_scale = math.sqrt((1.0 / max(cnt[i], 1) + 1.0 / max(cnt[j], 1)) / 2.0)
            if rel_gap(ys[i], ys[j]) > 2.0 * noise * se_scale:
                out.append((i, j))
    return out


def taus(dx: np.ndarray, dy: np.ndarray, empty: float = 0.0) -> np.ndarray:
    """Kendall tau per row from pairwise differences; `empty` for a row with no resolved pair."""
    s = np.sign(dx) * np.sign(dy)  # +1 concordant, -1 discordant, 0 tie
    c, d = (s > 0).sum(axis=-1).astype(float), (s < 0).sum(axis=-1).astype(float)
    tot = c + d
    return np.where(tot > 0, (c - d) / np.where(tot > 0, tot, 1.0), empty)


def perm_p(stat, perms: np.ndarray, obs: float, n_pairs: int, exact=False) -> tuple[float, float]:
    """One-sided p-values (p_pos, p_neg) of `obs` against stat(perms), non-finite draws aside."""
    m = ge = le = 0
    rows = max(1, PERM_CHUNK_CELLS // n_pairs)
    for start in range(0, len(perms), rows):
        s = stat(perms[start : start + rows])
        s = s[np.isfinite(s)]
        m += int(s.size)
        ge += int((s >= obs - TIE_EPS).sum())
        le += int((s <= obs + TIE_EPS).sum())
    if m == 0:
        return 1.0, 1.0
    if exact:
        return ge / m, le / m
    return (ge + 1) / (m + 1), (le + 1) / (m + 1)  # Monte-Carlo add-one: p is never exactly 0


def tau_restricted(xs: list[float], ys: list[float], resolved: list[tuple]) -> tuple:
    """(tau, effective pairs) over the resolved pairs, skipping x ties."""
    if not resolved:
        return None, 0
    ii, jj = np.array(resolved, dtype=int).T
    x, y = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    dx, dy = x[ii] - x[jj], y[ii] - y[jj]
    n = int(np.count_nonzero(np.sign(dx) * np.sign(dy)))
    return (float(taus(dx, dy)) if n else None), n


@functools.lru_cache(maxsize=4)  # the tau gate and faithfulness test the same pairs
def kendall_perm_p(xs: tuple, ys: tuple, resolved: tuple, tau_obs) -> tuple:
    """One-sided permutation p-values (p_pos, p_neg) of the restricted tau over one mask."""
    n = len(xs)
    if tau_obs is None or not resolved:
        return 1.0, 1.0
    ii, jj = np.array(resolved, dtype=int).T
    x, y = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    dy = y[ii] - y[jj]
    exact = n <= PERM_EXACT_MAX_N
    perms: np.ndarray
    if exact:
        perms = np.array(list(permutations(range(n))), dtype=int).reshape(-1, n)
    else:
        rng = np.random.default_rng(0)
        k = min(PERM_MC_SAMPLES, max(PERM_MC_MIN, PERM_MC_CELLS // len(resolved)))
        perms = np.array([rng.permutation(n) for _ in range(k)])

    def tau(rows: np.ndarray) -> np.ndarray:
        xp = x[rows]
        return taus(xp[:, ii] - xp[:, jj], dy, empty=np.nan)

    return perm_p(tau, perms, tau_obs, len(resolved), exact)


def eprocess(xs: list[float], ys: list[float], noise: float) -> tuple:
    """Running maxima (E_pos, E_neg) of two anytime-valid rank e-processes."""

    def rr(v, m):  # newest element's average relative rank in (0,1]
        less = sum(1 for z in v if z < v[-1])
        eq = sum(1 for z in v if z == v[-1])
        return (less + (eq + 1) / 2.0) / m

    thr = 2.0 * noise if noise > 0 else MIN_SEP
    ep = en = ep_max = en_max = 1.0
    for k in range(1, len(xs)):
        yard, real = xs[: k + 1], ys[: k + 1]
        if min((rel_gap(real[-1], z) for z in real[:-1]), default=1.0) <= thr:
            continue  # newest real within noise: no bet this look
        m = k + 1
        g = (rr(yard, m) - 0.5 * (m + 1) / m) * (2.0 * rr(real, m) - 1.0)
        ep, en = max(WEALTH_FLOOR, ep * (1.0 + g)), max(WEALTH_FLOOR, en * (1.0 - g))
        ep_max, en_max = max(ep_max, ep), max(en_max, en)
    return ep_max, en_max


def lcb(xs: list[float], noise: float) -> float:
    """Median minus one median-SE, its spread floored by the noise: one lucky grade wins no tie."""
    if not xs:
        return float("-inf")
    m = statistics.median(xs)
    sd = statistics.stdev(xs) if len(xs) > 1 else 0.0
    return m - MEDIAN_SE * max(sd, noise * abs(m)) / math.sqrt(len(xs))


def median_ci(xs: list[float]) -> tuple[float | None, float]:
    """(median, 95% Student-t CI half-width of the median), or (None, 0.0) without samples."""
    if not xs:
        return None, 0.0
    n = len(xs)
    se = MEDIAN_SE * statistics.stdev(xs) / math.sqrt(n) if n > 1 else 0.0
    crit = float(t.ppf(0.975, n - 1)) if n > 1 else 1.96
    return statistics.median(xs), crit * se


def clearly_above(a: list[float], b: list[float], least: int) -> bool:
    """Whether a's 95% CI lies above b's; each needs `least` samples (an empty b is cleared)."""
    if len(a) < least:
        return False
    if not b:
        return True
    if len(b) < least:
        return False
    (am, aci), (bm, bci) = median_ci(a), median_ci(b)
    return am is not None and bm is not None and am - aci > bm + bci


def noise_floor(threshold: float) -> float:
    return threshold if threshold > 0 else MIN_SEP


def replicate_noise(groups: list) -> float:
    """The per-grade relative noise of the replicated groups (chi-square upper bound), else 0."""
    return measured_noise(drop_collapsed([g for g in groups if len(g) >= 2]))


def rel_se(cv: float, n1: int, n2: int) -> float:
    """The standard error of the relative gap between medians of n1 and n2 grades at noise cv."""
    return cv * math.sqrt(1 / n1 + 1 / n2)


def standing(xs: list[float], bs: list[float], prior: float, exact: bool) -> str:
    """C or p over the baseline (SKILL.md Vocabulary); noise is xs's scatter, floored by prior."""
    if not xs or not bs:
        return ""
    med, base = statistics.median(xs), statistics.median(bs)
    clear = med - base > 2 * prior * abs(base)
    se = rel_se(max(measured_noise([xs]), prior), len(xs), len(bs))
    if (exact and clear) or (len(xs) >= 2 and med - base > 2 * se * abs(base)):
        return "C"
    return "p" if clear else ""


def promotes(
    new: float, new_s: list, cur: float, cur_s: list, threshold: float, prior: float
) -> bool:
    """Whether `new` replaces the crown: its median gain beats the band or 2 SEs of the noise."""
    ns, cs = numbers(new_s) or [new], numbers(cur_s) or [cur]
    med_new, med_cur = statistics.median(ns), statistics.median(cs)
    cv = max(measured_noise([ns, cs]), prior)
    if cv > 0 and med_cur != 0:
        rel_gain = (med_new - med_cur) / abs(med_cur)
        se_rel = rel_se(cv, len(cs), len(ns))
        return rel_gain > PROMOTE_BAND or rel_gain > 2.0 * se_rel
    return med_new > med_cur + abs(med_cur) * threshold
