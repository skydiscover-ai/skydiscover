"""Lens verdicts, and the accept and top-1 lenses; the rank lenses live in rank.py."""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from . import stats

GOOD, BAD, ND = "GOOD", "BAD", "NOT-DETERMINED"
MIRAGE, TRUSTED, UNVALIDATED = "MIRAGE", "TRUSTED", "UNVALIDATED"
STRUCT_EPS = 1e-3  # a deterministic reconstruction must match within this (rounding, not noise)
FALSE_ACCEPT = (
    "revert the flagged accepted step; the yardstick is misleading at decisions: rebuild or "
    "broaden it before climbing further"
)
CONFIRM_ACCEPT = (
    "confirm the accepted step head-to-head: >=2 real grades of the new and previous state"
)
INVERTED = "the yardstick's leader is not the real winner; broaden it to cover where {} wins"
TOP_PAIR = "spend more confirms on the top pair, or treat as tied"
DECLARE_AGG = "declare the task's aggregator (fidelity.aggregator, + weight_field if weighted)"


def lens(verdict: str, reason: str, confidence: str, steer: str | None, **ev: Any) -> dict:
    """A lens's reading: its evidence with the verdict, reason, confidence, and steer."""
    ev.update(verdict=verdict, reason=reason, confidence=confidence, steer=steer)
    return ev


def welch(a: list[float], b: list[float], noise_prior: float, exact: bool) -> dict:
    """Difference-of-means test for a (new) vs b (prev), variances floored by noise_prior."""
    na, nb = len(a), len(b)
    ma, mb = stats.mean(a), stats.mean(b)
    va = max(stats.var(a), (noise_prior * ma) ** 2)
    vb = max(stats.var(b), (noise_prior * mb) ** 2)
    ta, tb = va / max(na, 1), vb / max(nb, 1)
    se = math.sqrt(ta + tb)
    diff = ma - mb
    tval = diff / se if se > 0 else 0.0
    if exact:
        df = math.inf  # an exact grader's noise is its prior, known: one grade a side suffices
    elif na >= 2 and nb >= 2 and (ta + tb) > 0:
        df = (ta + tb) ** 2 / (ta**2 / (na - 1) + tb**2 / (nb - 1))
    else:
        df = 1.0  # leaning on the prior floor widens the critical value
    enough = (exact or (na >= 2 and nb >= 2)) and se > 0  # inexact: >=2 grades a side
    out = {"diff": diff, "t": tval, "df": df, "na": na, "nb": nb, "ma": ma, "mb": mb}
    return {**out, "enough": enough}


def direction(w: dict, alpha: float, k: int, noise_prior: float) -> str:
    """better / worse / indeterminate: Student-t significance and an effect above the prior."""
    if not w["enough"] or stats.rel_gap(w["ma"], w["mb"]) <= noise_prior:
        return "indeterminate"
    crit = stats.tcrit(alpha, k, w["df"])
    if w["t"] > crit:
        return "better"
    if w["t"] < -crit:
        return "worse"
    return "indeterminate"


def accepts_lens(accepts: list[dict], noise_prior: float, alpha: float, exact: bool) -> dict:
    """Welch-test each accept: BAD on a confirmed false accept, GOOD when all confirm, else ND."""
    backed = [a for a in accepts if a["prev"].get("real_runs") and a["new"].get("real_runs")]
    k = max(1, len(backed))
    agree: list[dict] = []
    false_acc: list[dict] = []
    indet: list[dict] = []
    results: list[dict] = []
    for i, a in enumerate(backed):
        w = welch(a["new"]["real_runs"], a["prev"]["real_runs"], noise_prior, exact)
        d = direction(w, alpha, k, noise_prior)
        rec = {"i": i, "dir": d, "t": round(w["t"], 3), "diff": round(w["diff"], 4)}
        results.append({**rec, "n_new": w["na"], "n_prev": w["nb"]})
        if d == "better":
            agree.append(rec)
        elif d == "worse":
            false_acc.append(rec)
        else:
            indet.append(rec)
    ev: dict = {"n_accepts": len(accepts), "n_agree": len(agree), "n_false_accept": len(false_acc)}
    ev.update(n_indeterminate=len(indet), accepts=results, alpha=alpha, bonferroni_k=k)
    if false_acc:
        why = f"{len(false_acc)} confirmed FALSE-ACCEPT(s): the yardstick accepted a regression"
        return lens(BAD, why, "full", FALSE_ACCEPT, **ev)
    if agree and not indet:
        why = f"all {len(agree)} confirmed accepts are real improvements beyond noise (Welch)"
        return lens(GOOD, why, "full", None, **ev)
    why = f"insufficient confirmed accepts ({len(agree)} real-better, {len(indet)} indeterminate)"
    return lens(ND, why, "abstain", None if exact else CONFIRM_ACCEPT, **ev)


def gmean(v: list[float]) -> float:
    return math.exp(sum(math.log(x) for x in v) / len(v))


def trimmed_gmean(v: list[float], trim: int) -> float:
    s = sorted(v)
    if trim > 0 and len(s) > 2 * trim:
        s = s[trim:-trim]
    return gmean(s)


def aggregators(n_cases: int, weighted: bool = False) -> dict[str, Callable[..., float]]:
    """Plausible per-case -> score aggregators; geomean and harmonic members need positivity."""
    members: dict[str, Callable[..., float]] = {
        "arith_mean": lambda v, w=None: float(np.mean(v)),
        "median": lambda v, w=None: float(np.median(v)),
        "sum": lambda v, w=None: float(np.sum(v)),
        "max": lambda v, w=None: float(np.max(v)),
        "min": lambda v, w=None: float(np.min(v)),
        "rms": lambda v, w=None: float(np.sqrt(np.mean(np.square(v)))),
        "geomean(trim=0)": lambda v, w=None: gmean(v),
        "harmonic_mean": lambda v, w=None: len(v) / sum(1.0 / x for x in v),
    }
    for t in range(1, (n_cases - 1) // 2 + 1):
        members[f"geomean(trim={t})"] = lambda v, w=None, _t=t: trimmed_gmean(v, _t)
    if weighted:  # sum(w) / sum(w / value), the sum(base)/sum(cand) form
        members["weighted_harmonic"] = lambda v, w: sum(w) / sum(wi / xi for wi, xi in zip(w, v))
    return members


def needs_positive(name: str) -> bool:
    return name.startswith("geomean") or name in ("harmonic_mean", "weighted_harmonic")


def declared_name(declared: dict) -> str | None:
    agg = declared.get("aggregator")
    if agg is None:
        t = declared.get("trim")
        return f"geomean(trim={t})" if t is not None else None
    if agg in ("geomean", "gmean", "geometric_mean"):
        return f"geomean(trim={declared.get('trim', 0)})"
    if agg in ("weighted_harmonic", "weighted", "seconds", "ratio"):
        return "weighted_harmonic"
    return str(agg)


def weighted_rows(per_case: list, weight_field: str | None) -> list[dict]:
    out = []
    for r in per_case if isinstance(per_case, list) else []:
        if isinstance(r, dict):
            nr = dict(r)
            if "weight" not in nr and weight_field and weight_field in nr:
                nr["weight"] = nr[weight_field]
            out.append(nr)
    return out


def case_values(g: dict) -> tuple[list[float], list[float]]:
    return [r["value"] for r in g["per_case"]], [r.get("weight", 1.0) for r in g["per_case"]]


def ranking(grade: dict[str, dict], fn: Callable[..., float]) -> tuple:
    def sc(c: str) -> float:
        try:
            v = fn(*case_values(grade[c]))
            return v if math.isfinite(v) else float("-inf")
        except Exception:  # a member that cannot score these cases ranks last
            return float("-inf")

    return tuple(sorted(grade, key=sc, reverse=True))


def infer_aggregator(grade: dict[str, dict], declared: dict) -> tuple:
    """(name, fn, source, fit_err, ambiguous): the declared or best-fitting aggregator."""
    names = list(grade)
    weighted = any("weight" in r for c in names for r in grade[c]["per_case"])
    members = aggregators(len(grade[names[0]]["per_case"]), weighted=weighted)
    fit_err = {}
    for an, af in members.items():
        errs = []
        for c in names:
            vals, w = case_values(grade[c])
            if needs_positive(an) and not all(x > 0 for x in vals):
                break
            try:
                errs.append(stats.rel_gap(af(vals, w), grade[c]["score"]))
            except Exception:  # this member cannot reconstruct these cases
                break
        else:
            if errs:
                fit_err[an] = float(np.mean(errs))
    if not fit_err:
        return "none", None, "none", 1.0, True
    order = sorted(fit_err, key=lambda n: fit_err[n])
    best, ambiguous = order[0], False
    if len(order) > 1 and abs(fit_err[order[1]] - fit_err[best]) < STRUCT_EPS:
        ambiguous = ranking(grade, members[best]) != ranking(grade, members[order[1]])
    source, want = "fit", declared_name(declared)
    if want and want not in members:  # declared but not reconstructible: abstain, never guess
        return "declared-unavailable", None, "declared-unavailable(abstain)", 1.0, True
    if want:
        best = want
        agree = fit_err.get(want, math.inf) <= fit_err[order[0]] + STRUCT_EPS
        source = "config+fit" if agree else "config(disagree)"
    return best, members[best], source, fit_err.get(best, 1.0), ambiguous


def reconstructs(grade: dict[str, dict], fn: Callable[..., float]) -> bool:
    for g in grade.values():
        vals, w = case_values(g)
        try:
            recon = fn(vals, w) if vals else float("nan")
        except Exception:  # a member that cannot score these cases does not reconstruct
            recon = float("nan")
        if not (vals and stats.rel_gap(recon, g["score"]) <= STRUCT_EPS):
            return False
    return True


def top1_lens(probe: dict, declared: dict, noise_prior: float, alpha: float) -> dict:
    """Is the yardstick's unique #1 the real #1 among probe's 2+ states (inversion is BAD)."""
    cands = probe["candidates"]
    ev: dict = {"probed": list(cands)}
    rank_score = {c: stats.mean(cands[c]["real_runs"]) for c in cands}
    wf = declared.get("weight_field")
    grade = {
        c: {
            "score": cands[c].get("recon_score", rank_score[c]),
            "per_case": weighted_rows(cands[c].get("per_case", []), wf),
        }
        for c in cands
    }
    yard_top = max(cands, key=lambda c: cands[c]["yardstick"])
    ordered = sorted(cands, key=lambda c: rank_score[c], reverse=True)
    real_top, runner = ordered[0], ordered[1]
    exact = bool(declared.get("deterministic"))
    w = welch(cands[real_top]["real_runs"], cands[runner]["real_runs"], noise_prior, exact)
    crit = stats.tcrit(alpha, len(cands), w["df"])
    sep = direction(w, alpha, len(cands), noise_prior) == "better"
    ev.update(yard_top=yard_top, real_top=real_top, runner=runner, separated=sep)
    if sep and real_top != yard_top:
        why = f"TOP-1 INVERSION: yardstick #1={yard_top} but real #1={real_top} (significant)"
        return lens(BAD, why, "full", INVERTED.format(real_top), **ev)
    if not sep:
        why = f"real top pair ({real_top} vs {runner}) not separable beyond noise"
        return lens(ND, why, "full", TOP_PAIR, **ev)
    agrees = f"yardstick top-1 ({yard_top}) confirmed as real top-1 (t={w['t']:.2f} > {crit:.2f})"
    if not all(grade[c]["per_case"] for c in cands):  # single number: no magnitude to vouch
        return lens(GOOD, agrees + "; no per-case reconstruct", "top-1-only", None, **ev)
    agg, fn, src, fiterr, ambiguous = infer_aggregator(grade, declared)
    ev.update(aggregator=agg, aggregator_source=src, aggregator_fit_error=fiterr)
    if fn is None or ambiguous:
        return lens(ND, "aggregator undetermined", "abstain", DECLARE_AGG, **ev)
    ev["reconstruct_ok"] = reconstructs(grade, fn)
    if not ev["reconstruct_ok"]:
        why = "the real score does not reconstruct from per-case (wrong aggregator or a correlate)"
        return lens(ND, why, "abstain", DECLARE_AGG, **ev)
    return lens(GOOD, agrees, "full", None, **ev)
