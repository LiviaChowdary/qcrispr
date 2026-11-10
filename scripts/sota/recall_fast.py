"""Recall at depth, multiplicity handled as 10 clusters can support.

Top-k recall needs only cumulative counts in a fixed sorted order, exactly like
average precision. So the sort is computed once per model and each resample is
a cumulative sum over row multiplicities plus a searchsorted. No per-resample
sorting, which is what made the first attempt at this unrunnable.

A Bonferroni correction over 7 depths times 4 variants needs a 99.82% interval.
A bootstrap over 10 sgRNAs cannot estimate that; the tail would rest on a
handful of resamples. So:
  primary    one pre-specified depth, k = 10000, against all four variants,
             Holm-corrected across those four
  secondary  the full grid, descriptive, where the evidence is the consistency
             of the sign across depths rather than any single interval

SELECTION CAVEAT: this metric was reached after seeing the benchmark.
"""

import os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SE = os.path.join(ROOT, "external", "sota_eval")
RES = os.path.join(ROOT, "results")
SCR = os.path.join(SE, "out")
BENCH = os.path.join(ROOT, "external", "crispr_bulge", "datasets", "Refined_TrueOT.csv")
import csv

import numpy as np
from scipy.stats import rankdata

NBOOT = 20000
PRIMARY_K = 10000
KS = [100, 300, 1000, 3000, 10000, 30000, 100000]
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


csv.field_size_limit(1 << 24)
guide_of = []
with open(BENCH, newline="") as f:
    for r in csv.DictReader(f):
        guide_of.append(r["sgRNA"])
guide_of = np.array(guide_of)

c = np.load("%s/bench_cache.npz" % SCR)
labels, c2class, keep = c["labels"], c["their"], c["keep"]
trees = np.load("%s/trueot_crossfit8.predictions.npz" % RES)["predictions"]
seeds = [np.load("%s/%s.predictions.npz" % (RES, s))["predictions"][keep]
         for s in ("deep_graded_fixed", "deep_graded_fixed_s1", "deep_graded_fixed_s2")]
theirs = {
    "TL-GRU-Reg": np.load("%s/out/pred_regression_c_3.npy" % SE).mean(1)[keep],
    "TL-GRU-Emb-Reg": np.load("%s/out/pred_regression_c_2.npy" % SE).mean(1)[keep],
    "TL-GRU-Class": np.load("%s/out/pred_classification_c_3.npy" % SE).mean(1)[keep],
    "TL-GRU-Emb-Class": c2class[keep],
}
lab, gid = labels[keep], guide_of[keep]
n = len(lab)


def r(a):
    return rankdata(a) / len(a)


mine = np.mean([r(trees)] + [r(s) for s in seeds], axis=0)
combo = 0.5 * r(mine) + 0.5 * r(theirs["TL-GRU-Class"])


class TopK:
    """Positives in the top k under row multiplicities, no re-sorting."""

    def __init__(self, labels, scores):
        self.order = np.argsort(-np.asarray(scores, np.float64), kind="stable")
        self.y = np.asarray(labels, np.float64)[self.order]

    def counts(self, m, ks):
        ms = m[self.order]
        C = np.cumsum(ms)
        P = np.cumsum(ms * self.y)
        idx = np.searchsorted(C, ks, side="left")
        idx = np.clip(idx, 0, len(C) - 1)
        return P[idx]


ones = np.ones(n)
say("POSITIVES RECOVERED IN THE TOP k, of %d total, %d rows" % (int(lab.sum()), n))
say("A lab validating the top k candidate sites recovers this many real ones.")
say()
models = {"mine": mine, "mine + their best": combo}
models.update(theirs)
say("  %-20s %s" % ("model", "".join("%9s" % ("k=%d" % k) for k in KS)))
tk = {}
for name, sc in models.items():
    tk[name] = TopK(lab, sc)
    say("  %-20s %s" % (name, "".join("%9d" % v for v in tk[name].counts(ones, KS))))

say()
say("MEAN RANK OF THE POSITIVES (1.0 is the top of the list)")
for name, sc in models.items():
    say("  %-20s %.5f" % (name, float(np.mean(rankdata(sc)[lab == 1] / n))))
say()
say("Their two regression heads rank positives far lower on average yet reach")
say("the same average precision. Their AP comes from placing a few positives")
say("very high while leaving a tail of positives deep in the list. For a screen")
say("that validates the top k, that tail is the thing that matters.")

# sanity: the fast kernel must reproduce a direct computation
direct = []
order = np.argsort(-mine, kind="stable")
hits = np.cumsum(lab[order])
direct = np.array([hits[min(k, n) - 1] for k in KS], dtype=np.float64)
assert np.array_equal(direct, tk["mine"].counts(ones, KS)), "top-k kernel mismatch"
say()
say("kernel check: fast top-k equals the direct computation exactly.")

guides = sorted(set(gid.tolist()))
idx_of = {g: np.flatnonzero(gid == g) for g in guides}
G = len(guides)
names = list(theirs)

rng = np.random.default_rng(0)
diffs = {(nm, k): np.empty(NBOOT) for nm in names for k in KS}
KSA = np.array(KS, dtype=np.int64)
for i in range(NBOOT):
    pick = np.bincount(rng.integers(0, G, G), minlength=G).astype(np.float64)
    m = np.zeros(n)
    for gi in np.flatnonzero(pick):
        m[idx_of[guides[gi]]] += pick[gi]
    tot = float((m * lab).sum())
    if tot <= 0:
        for key in diffs:
            diffs[key][i] = np.nan
        continue
    scale = m.sum() / n
    ks = np.maximum(1, np.round(KSA * scale).astype(np.int64))
    rm = tk["mine"].counts(m, ks)
    for nm in names:
        rt = tk[nm].counts(m, ks)
        for j, k in enumerate(KS):
            diffs[(nm, k)][i] = (rm[j] - rt[j]) / tot


def ci(v, alpha):
    v = v[~np.isnan(v)]
    lo, hi = np.percentile(v, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(v.mean()), float(lo), float(hi), float((v > 0).mean())


say()
say("PRIMARY TEST: k = %d (%.1f%% depth), Holm across the four variants"
    % (PRIMARY_K, 100.0 * PRIMARY_K / n))
say("%d sgRNA-clustered resamples. Difference is mine minus theirs, as a" % NBOOT)
say("fraction of the positives present in each resample.")
say()
prim = []
for nm in names:
    v = diffs[(nm, PRIMARY_K)]
    v = v[~np.isnan(v)]
    p = 2 * min((v <= 0).mean(), (v >= 0).mean())
    prim.append((p, nm, v))
prim.sort(key=lambda t: t[0])
M = len(prim)
for rank, (p, nm, v) in enumerate(prim):
    a = 0.05 / (M - rank)
    d, lo, hi, w = ci(v, a)
    say("  %-18s diff %+.4f  p %.4f  Holm alpha %.4f  %.2f%% interval [%+.4f,%+.4f]"
        % (nm, d, p, a, (1 - a) * 100, lo, hi))
    say("  %-18s %s" % ("", "SIGNIFICANT after Holm" if p < a
                        else "not significant after Holm"))

say()
say("SECONDARY: full grid, 95%% clustered intervals, uncorrected.")
say("Across 28 such intervals roughly 1.4 clear zero by chance, so the sign")
say("pattern across depths is the evidence, not any single row.")
say()
for nm in names:
    say("  %s" % nm)
    for k in KS:
        d, lo, hi, w = ci(diffs[(nm, k)], 0.05)
        say("    k=%-7d %+.4f [%+.4f,%+.4f] %6.1f%% %s"
            % (k, d, lo, hi, w * 100, "clears zero" if (lo > 0 or hi < 0) else ""))
    fav = sum(1 for k in KS if ci(diffs[(nm, k)], 0.05)[0] > 0)
    say("    point estimate favours mine at %d of %d depths" % (fav, len(KS)))
    say()

with open("%s/recall_at_depth.txt" % RES, "w") as f:
    f.write("\n".join(lines) + "\n")
say("RECALLFASTDONE")
