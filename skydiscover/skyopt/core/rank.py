"""Rank lenses on (yardstick, real) pairs: tau gate, faithfulness, gain size, and per case."""

from __future__ import annotations

import math
import statistics

import numpy as np

from . import stats
from .lenses import BAD, GOOD, MIRAGE, ND, TRUSTED, UNVALIDATED, lens
from .stats import FAITH_MATH_FLOOR

TAU_FLOOR = 0.5  # minimum restricted tau before a writer may climb on a yardstick
TAU_MIN_STATES = 2 * FAITH_MATH_FLOOR  # fewer resolved states give an unstable tau
REBUILD_TAU_CEIL = 0.25  # rebuild only a powered yardstick below this; a higher tau needs data
COVERAGE_BAND = (0.5, 1.2)  # a faithful magnitude implies a coverage inside this band
AMDAHL_TOL = 1.5  # the real gain must sit within this factor of the Amdahl prediction
MAGNITUDE_K = 2.0  # a magnitude lens fires once real and yardstick gains differ by this factor
GAIN_FLOOR = 1e-9
CERT_MIN_RESOLVED = 2 * FAITH_MATH_FLOOR  # resolved states a direct certificate needs
MORE = "gather more graded states with distinct yardstick readings"
REPLICATE = "re-grade one state (grade.py --again) so the noise floor is measured"
REBUILD = "rebuild your yardstick: it does not rank like the real grade"
SWITCH = (
    "switch the yardstick type (e.g. wall-clock timing -> a deterministic instruction or cycle "
    "count, or a reduced subset of the real cases): re-tuning this type will not help; keep the "
    "target and technique family"
)
BACKWARDS = (
    "your yardstick ranks BACKWARDS vs the real grade: switch its type now (a deterministic count, "
    "crn-paired, or a reduced subset of the real cases) and gather nothing more on it; keep the "
    "target and technique family"
)
SPREAD = "gather more spread-apart graded states so the rank reaches significance"
MIRAGE_STEER = "rebuild your yardstick: it reads gains the real grade does not deliver"
INFLATION = "audit the win for grader gaming (cache, warmup, measurement exploit)"
SIZE_ONLY = "trust the yardstick for ranking, not for the size of a predicted gain"
POSITIVE = "use a strictly positive score"
COST_SPAN_MIN = 0.5  # a per-case GOOD must span at least this share of the declared weight
ILL_CONDITIONED = 0.99  # |tau| at which the covariate fully explains x or y
N_BINS = 8  # most z strata the permutation null shuffles x within
N_PERMS = 2000  # seeded Monte-Carlo permutations of that null
REBUILD_CASES = (
    "rebuild with a different decomposable construction: measure each case, don't estimate"
)
MISMATCH = (
    "name your yardstick's per_case cases exactly like the grader's (the grade's detail.per_case), "
    "or declare fidelity.case_alias, so the per-case lens can rank your yardstick"
)


def gate_params(declared: dict) -> dict:
    """The tau gate's floor, minimum states, and alpha: task CONFIG fidelity.tau_* or defaults."""

    def get(key: str, default: float) -> float:
        return default if declared.get(key) is None else declared[key]

    return {
        "floor": float(get("tau_floor", TAU_FLOOR)),
        "min_states": int(get("tau_min_states", TAU_MIN_STATES)),
        "alpha": float(get("tau_alpha", stats.ALPHA)),
    }


def usable(pairs: list[dict]) -> list[dict]:
    return [p for p in pairs if stats.finite(p.get("yardstick")) and stats.finite(p.get("real"))]


def restricted_tau(pairs: list[dict], noise: float, need: int) -> tuple[dict, dict | None]:
    """The shared restricted-tau test: (evidence, numbers), or (evidence with why/fix, None)."""
    ps = usable(pairs)
    ev: dict = {"n_pairs": len(ps), "tau": None, "n_resolved_states": 0}
    if len(ps) < need:
        return {**ev, "why": f"only {len(ps)} pairs; need >= {need}", "fix": MORE}, None
    xs, ys, ns = [p["yardstick"] for p in ps], [p["real"] for p in ps], [p.get("n", 1) for p in ps]
    if min(ys) <= 0:
        return {**ev, "why": "real scores are not strictly positive", "fix": POSITIVE}, None
    resolved = stats.resolved_pairs(ys, noise, ns)
    k = ev["n_resolved_states"] = len({i for pr in resolved for i in pr})
    if k < need:
        return {
            **ev,
            "why": f"only {k} states separate beyond noise (need >= {need})",
            "fix": MORE,
        }, None
    tau, neff = stats.tau_restricted(xs, ys, resolved)
    if tau is None:
        return {**ev, "why": "the yardstick is flat over the resolved states", "fix": MORE}, None
    p_pos, p_neg = stats.kendall_perm_p(tuple(xs), tuple(ys), tuple(resolved), tau)
    ev.update(tau=round(tau, 3), p_pos=round(p_pos, 6), p_neg=round(p_neg, 6), n_effective=neff)
    return ev, {"xs": xs, "ys": ys, "tau": tau, "p_pos": p_pos, "p_neg": p_neg, "k": k}


def tau_gate(
    pairs: list[dict], noise: float, *, floor: float, min_states: int, alpha: float
) -> dict:
    """May the writer climb on this yardstick: TRUSTED, MIRAGE, or UNVALIDATED."""
    if not noise > 0:
        return lens(UNVALIDATED, "noise unmeasured: cannot validate the rank", "abstain", REPLICATE)
    ev, r = restricted_tau(pairs, noise, min_states)
    if r is None:
        return lens(UNVALIDATED, ev.pop("why"), "abstain", ev.pop("fix"), **ev)
    tau, p_pos, p_neg = r["tau"], r["p_pos"], r["p_neg"]
    sig = f"tau={tau:.2f} over {ev['n_effective']} resolved pairs"
    if tau >= floor and p_pos <= alpha:
        return lens(TRUSTED, f"{sig} clears the floor {floor:.2f}: a real hill", "full", None, **ev)
    if tau >= floor or (p_pos > alpha and p_neg > alpha):  # consistent with noise either way
        why = f"under-powered: {sig}, p_pos={p_pos:.3f}, p_neg={p_neg:.3f}"
        return lens(UNVALIDATED, why, "provisional", SPREAD, **ev)
    if tau < 0 and p_neg <= alpha:
        why = f"BACKWARDS: {sig}, p_neg={p_neg:.3f}"
        return lens(MIRAGE, why, "full", BACKWARDS, backwards=True, **ev)
    return lens(MIRAGE, f"MIRAGE: {sig} is below the floor {floor:.2f}", "full", SWITCH, **ev)


def amdahl(local_gain: float, p_cost: float) -> float:
    p, s = min(max(p_cost, 0.0), 0.999999), max(local_gain, GAIN_FLOOR)
    return 1.0 / ((1 - p) + p / s)


def implied_magnitude(xs: list[float], ys: list[float], coverage: float | None) -> dict:
    """The Amdahl-implied coverage from the widest yardstick span, and the declared prediction."""
    lo = min(range(len(xs)), key=lambda i: xs[i])
    hi = max(range(len(xs)), key=lambda i: xs[i])
    out: dict = {"local_gain": None, "actual_global": None, "implied_coverage": None}
    out["predicted_upper"] = None
    if not (xs[lo] > 0 and xs[hi] > 0 and ys[lo] > 0 and ys[hi] > 0) or xs[hi] == xs[lo]:
        return out
    lg, ag = xs[hi] / xs[lo], ys[hi] / ys[lo]
    out.update(local_gain=lg, actual_global=ag)
    if lg > 1:
        out["implied_coverage"] = (1.0 - 1.0 / ag) / (1.0 - 1.0 / lg)
    if coverage is not None:
        out["predicted_upper"] = amdahl(lg, coverage)
    return out


def faithfulness(pairs: list[dict], noise: float, coverage: float | None = None) -> dict:
    """Does the yardstick rank states like the real grade: GOOD, BAD, or NOT-DETERMINED."""
    ev, r = restricted_tau(pairs, noise, FAITH_MATH_FLOOR)
    if r is None:
        return lens(ND, ev.pop("why"), "abstain", ev.pop("fix"), **ev)
    tau, p_pos, p_neg = r["tau"], r["p_pos"], r["p_neg"]
    e_pos, e_neg = stats.eprocess(r["xs"], r["ys"], noise)
    ev.update(implied_magnitude(r["xs"], r["ys"], coverage), faith_noise=float(noise))
    sig = f"tau={tau:.2f}, n={ev['n_pairs']}"
    if p_neg <= stats.ALPHA:  # distrust needs no noise floor
        ev["run_certified"] = e_neg >= stats.EPROCESS_THRESH
        return lens(
            BAD, f"anti-tracks the real grade ({sig}, p={p_neg:.3f})", "full", REBUILD, **ev
        )
    if p_pos <= stats.ALPHA and noise <= 0:
        why = f"ranks with the real grade ({sig}) but noise is unmeasured"
        return lens(ND, why, "abstain", REPLICATE, **ev)
    if p_pos <= stats.ALPHA:
        ev["run_certified"] = e_pos >= stats.EPROCESS_THRESH
        ic, ag, pu = ev["implied_coverage"], ev["actual_global"], ev["predicted_upper"]
        full = ic is not None and COVERAGE_BAND[0] <= ic <= COVERAGE_BAND[1]
        if pu is not None and ag is not None and (ag > pu * AMDAHL_TOL or ag < pu / AMDAHL_TOL):
            full = False  # the declared coverage predicts a gain the real grade does not show
        if full:
            return lens(GOOD, f"tracks the real grade ({sig}, p={p_pos:.3f})", "full", None, **ev)
        why = f"tracks the real grade's ranking ({sig}) but not its gain sizes"
        return lens(GOOD, why, "directional-only", SIZE_ONLY, **ev)
    weak = noise > 0 and r["k"] >= 2 * FAITH_MATH_FLOOR and 0 <= tau < REBUILD_TAU_CEIL
    ev["rebuild_eligible"] = weak
    why = f"leaning, not significant ({sig}, p_pos={p_pos:.3f}, p_neg={p_neg:.3f})"
    return lens(ND, why, "provisional", REBUILD if weak else SPREAD, **ev)


def certified(faith: dict, noise: float) -> bool:
    """A GOOD or BAD rank, run-certified or direct on measured noise."""
    sig = min(faith.get("p_pos", 1.0), faith.get("p_neg", 1.0))
    direct = (
        noise > 0 and faith["n_resolved_states"] >= CERT_MIN_RESOLVED and 2 * sig <= stats.ALPHA
    )
    return faith["verdict"] in (GOOD, BAD) and (bool(faith.get("run_certified")) or direct)


def gain_ratios(pairs: list[dict], base: dict, noise: float, real_gain_too: bool) -> list[float]:
    """Real over yardstick fractional gains vs `base`, where the yardstick's clears the noise."""
    rb, yb = base["real"], base["yardstick"]
    floor = max(GAIN_FLOOR, 2.0 * max(noise, 0.0))
    out = []
    for p in pairs:
        yg, rg = (p["yardstick"] - yb) / abs(yb), (p["real"] - rb) / abs(rb)
        if yg > floor and (rg > floor or not real_gain_too):
            out.append(rg / yg)
    return out


def beyond(xs: list[float], alpha: float, limit: float, upper: bool) -> bool:
    """Whether the one-sided t bound on mean(xs) clears `limit` (stays below it if `upper`)."""
    m, v = stats.mean(xs), stats.var(xs)
    se = math.sqrt(v / len(xs)) if v > 0 else 0.0
    tc = stats.tcrit(alpha, 1, len(xs) - 1)
    return m + tc * se < limit if upper else m - tc * se > limit


def mirage(ps: list[dict], base: dict, noise: float, alpha: float) -> dict | None:
    """Does the real grade deliver under 1/k of the yardstick's claimed gains."""
    cs = gain_ratios(ps, base, noise, real_gain_too=False)
    if len(cs) < FAITH_MATH_FLOOR:
        return None
    med, inv_k = float(statistics.median(cs)), 1.0 / MAGNITUDE_K
    sure = noise > 0 and med < inv_k and beyond(cs, alpha, inv_k, upper=True)
    return {"corroboration": round(med, 3), "bad": med < inv_k, "confident": sure}


def inflation(ps: list[dict], base: dict, noise: float, alpha: float, blind: bool) -> dict | None:
    """Are real gains at least k times the yardstick's (grader gaming); never sure when `blind`."""
    rs = gain_ratios(ps, base, noise, real_gain_too=True)
    if len(rs) < FAITH_MATH_FLOOR:
        return None
    med, logs = float(statistics.median(rs)), [math.log(r) for r in rs]
    sure = noise > 0 and med >= MAGNITUDE_K and beyond(logs, alpha, math.log(MAGNITUDE_K), False)
    return {"ratio": round(med, 3), "bad": med >= MAGNITUDE_K, "confident": sure and not blind}


def size_bads(mir: dict | None, infl: dict | None) -> list[dict]:
    out = []
    if mir and mir["bad"]:
        why = f"MIRAGE: the real grade delivered ~{mir['corroboration']:.2f} of the claimed gain"
        out.append(lens(BAD, why, "full" if mir["confident"] else "provisional", MIRAGE_STEER))
    if infl and infl["bad"]:
        why = f"INFLATION: the real gain is ~{infl['ratio']:.1f}x the yardstick's"
        out.append(lens(BAD, why, "full" if infl["confident"] else "provisional", INFLATION))
    return out


def gain_size(pairs: list[dict], noise: float, blind: bool = False) -> dict:
    """Is the size of the yardstick's gains honest: GOOD, BAD (mirage or inflation), or ND."""
    ps = usable(pairs)
    base = min(ps, key=lambda p: p["real"]) if len(ps) >= FAITH_MATH_FLOOR else None
    if base is None or not (base["real"] > 0 and base["yardstick"] > 0):
        return lens(ND, "no positive lowest-real state to anchor gain sizes", "provisional", MORE)
    mir, infl = mirage(ps, base, noise, stats.ALPHA), inflation(ps, base, noise, stats.ALPHA, blind)
    ev = {"mirage": mir, "inflation": infl}
    bads = size_bads(mir, infl)
    if bads:
        return {**bads[0], **ev}
    if mir:
        return lens(
            GOOD, "the real grade corroborates the claimed gains", "provisional", None, **ev
        )
    return lens(ND, "too few states gained beyond noise", "provisional", MORE, **ev)


def shuffled(xs: np.ndarray, zs: np.ndarray) -> tuple[np.ndarray, int]:
    """N_PERMS seeded copies of xs, each shuffled within strata of z, and the strata count."""
    n = len(xs)
    order = sorted(range(n), key=lambda i: zs[i])
    k = max(2, min(N_BINS, n // 2))
    idxs = [np.asarray(b) for b in (order[j * n // k : (j + 1) * n // k] for j in range(k))]
    idxs = [b for b in idxs if len(b) > 1]
    rng, perms = np.random.default_rng(0), np.empty((N_PERMS, n))
    for m in range(N_PERMS):
        perms[m] = xs
        for ix in idxs:
            perms[m, ix] = xs[rng.permutation(ix)]
    return perms, k


def confounded(triples: list[dict], noise: float, cost_span=None) -> dict:
    """Partial Kendall tau_xy.z against a within-z-strata permutation null: GOOD / BAD / ND."""
    keys = ("yardstick", "real", "z")
    rows = [[t[k] for k in keys] for t in triples if all(stats.finite(t.get(k)) for k in keys)]
    n = len(rows)
    ev: dict = {"n_pairs": n, "controlled": True}
    if stats.finite(cost_span):
        ev["cost_span"] = round(float(cost_span), 3)
    if n < FAITH_MATH_FLOOR:
        why = f"only {n} cases carry the confounder covariate"
        return lens(ND, why, "abstain", "emit per-case readings on more cases", **ev)
    if min(r[1] for r in rows) <= 0:
        return lens(ND, "per-case reals are not strictly positive", "abstain", POSITIVE, **ev)
    xs, ys, zs = (np.array([r[i] for r in rows], dtype=float) for i in range(3))
    rp = stats.resolved_pairs(list(ys), noise)
    ev["n_within_pairs"] = len(rp)
    if len(rp) < FAITH_MATH_FLOOR:
        why = f"only {len(rp)} resolved pairs: the per-case gains are within noise"
        return lens(ND, why, "abstain", "more cases, or replicate for a tighter noise floor", **ev)
    ii, jj = np.array(rp, dtype=int).T
    dy, dz = ys[ii] - ys[jj], zs[ii] - zs[jj]
    tyz, txz = float(stats.taus(dz, dy)), float(stats.taus(xs[ii] - xs[jj], dz))
    ev["tau_xz"] = round(txz, 3)
    if abs(txz) >= ILL_CONDITIONED or abs(tyz) >= ILL_CONDITIONED:
        why = f"the covariate ~fully explains the yardstick (tau_xz={txz:.2f}) or the gain"
        return lens(ND, why, "abstain", "make each case's reading predict its gain, not size", **ev)

    def partial(xm: np.ndarray) -> np.ndarray:
        dx = xm[..., ii] - xm[..., jj]
        txy, t3 = stats.taus(dx, dy), stats.taus(dx, dz)
        return (txy - t3 * tyz) / np.sqrt(np.maximum(1e-12, (1.0 - t3 * t3) * (1.0 - tyz * tyz)))

    obs = float(partial(xs))
    perms, ev["n_bins"] = shuffled(xs, zs)
    p_pos, p_neg = stats.perm_p(partial, perms, obs, len(rp))
    ev.update(tau=round(obs, 3), p_pos=round(p_pos, 6), p_neg=round(p_neg, 6))
    sig = f"partial tau_xy.z={obs:.2f}"
    if p_neg <= stats.ALPHA:
        why = f"the yardstick ANTI-predicts the per-case gain beyond size ({sig}, p={p_neg:.3f})"
        return lens(BAD, why, "full", REBUILD, **ev)
    if p_pos <= stats.ALPHA and noise <= 0:
        why = f"predicts the per-case gain beyond size ({sig}) but noise is unmeasured"
        return lens(ND, why, "abstain", REPLICATE, **ev)
    if p_pos <= stats.ALPHA and stats.finite(cost_span) and cost_span < COST_SPAN_MIN:
        why = f"predicts the per-case gain ({sig}) on only {cost_span:.0%} of the declared cost"
        return lens(ND, why, "provisional", "measure the heaviest cases (by weight_field)", **ev)
    if p_pos <= stats.ALPHA:
        why = f"predicts the per-case GAIN beyond case size ({sig}, p={p_pos:.3f})"
        return lens(GOOD, why, "full", None, **ev)
    powered, weak = len(rp) >= 2 * FAITH_MATH_FLOOR, 0 <= obs < REBUILD_TAU_CEIL
    ev["rebuild_eligible"] = powered and weak
    why = f"leaning ({sig}, p_pos={p_pos:.3f}, p_neg={p_neg:.3f}), not significant beyond size"
    if ev["rebuild_eligible"]:
        steer = REBUILD_CASES
    elif powered and obs >= REBUILD_TAU_CEIL:
        steer = "gather more cases or replicates: the per-case rank leans faithful"
    else:
        steer = "gather more cases spread across the covariate range"
    return lens(ND, why, "provisional", steer, **ev)


def aliased(rows: list, declared: dict) -> dict:
    """{real case name: value} for the yardstick's per-case rows, renamed by fidelity.case_alias."""
    alias = declared.get("case_alias")
    alias = {str(k): str(v) for k, v in alias.items()} if isinstance(alias, dict) else {}
    out = {}
    for r in rows or []:
        if isinstance(r, dict) and r.get("case") is not None:
            case = str(r["case"])
            out[alias.get(case, case)] = r.get("value")
    return out


def share(rows: list, field: str | None, cases: set) -> float | None:
    """The share of the rows' declared weight that falls on these cases."""
    tot = cov = 0.0
    for r in rows if field else []:
        w = r.get(field)
        if stats.finite(w) and w > 0:
            tot += w
            cov += w if str(r.get("case")) in cases else 0.0
    return cov / tot if tot > 0 else None


def coverage(seq: list[dict], claimed, declared: dict) -> float | None:
    """The coverage the lenses use: weight the yardstick covers, else the writer's valid claim."""
    ok = stats.finite(claimed) and 0.0 <= claimed <= 1.0
    for g in reversed(seq):
        if g.get("yard_per_case") and g.get("per_case"):
            names = set(aliased(g["yard_per_case"], declared))
            got = share(g["per_case"], declared.get("weight_field"), names) if names else None
            if got is not None:
                return max(0.0, min(1.0, got))
            break
    return float(claimed) if ok else None


def state_lens(state: dict, noise: float, cov: float | None, declared: dict) -> dict | None:
    """The per-case lens on the latest state: confounder-controlled when declared, else plain."""
    yl = aliased(state.get("yard_per_case") or [], declared)
    if not yl:
        return None
    field = declared.get("confounder_field")
    pairs, triples, joined = [], [], set()
    for r in state.get("per_case") or []:
        xv, rv = yl.get(str(r.get("case"))), r.get("value")
        if not (stats.finite(xv) and stats.finite(rv)):
            continue
        pairs.append({"yardstick": xv, "real": rv})
        if field and stats.finite(r.get(field)):
            triples.append({"yardstick": xv, "real": rv, "z": r[field]})
            joined.add(str(r.get("case")))
    span = share(state.get("per_case") or [], declared.get("weight_field"), joined)
    if field and len(triples) >= FAITH_MATH_FLOOR:
        return confounded(triples, noise, cost_span=span)
    if len(pairs) < FAITH_MATH_FLOOR:
        return None
    return {**faithfulness(pairs, noise, coverage=cov), "controlled": False}


def mismatch(state: dict, declared: dict) -> dict | None:
    """The yardstick's per-case names share none with the grader's: the per-case lens starves."""
    yl = set(aliased(state.get("yard_per_case") or [], declared))
    rl = {str(r["case"]) for r in state.get("per_case") or [] if r.get("case") is not None}
    if not yl or not rl or yl & rl:
        return None
    return {"yardstick_cases": sorted(yl)[:12], "real_cases": sorted(rl)[:12]}


def climb_trust(sp: dict | None, min_states: int) -> str:
    """Only a controlled per-case GOOD on enough resolved pairs grants trust; a BAD is a MIRAGE."""
    if not isinstance(sp, dict) or not sp.get("controlled"):
        return UNVALIDATED
    if sp.get("verdict") == BAD:
        return MIRAGE
    nres = sp.get("n_within_pairs")
    if sp.get("verdict") == GOOD and isinstance(nres, int) and nres >= min_states:
        return TRUSTED
    return UNVALIDATED


def combine_trust(whole: str | None, part: str | None) -> str:
    if MIRAGE in (whole, part):
        return MIRAGE
    return TRUSTED if TRUSTED in (whole, part) else UNVALIDATED
