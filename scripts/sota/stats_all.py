"""Statistics for the head-to-head, with a bootstrap that does not re-sort.

Average precision steps once per distinct score. Under resampling the scores
never change, only how many times each row appears, so the sort and the
distinct-score grouping can be computed once and each resample reduces to
segment sums over multiplicities. That is exact, not an approximation, and it
is validated against this project's own average_precision below.

Two uncertainty models are reported:
  row level     resample the rows, which is what every comparison in this
                field does, including mine until now
  sgRNA level   resample the 10 sgRNAs, which respects that the 100 positives
                are nested inside 10 guides and one guide holds 33 of them

For a cluster-correlated mean Var = sigma^2 (1/N + (N-1) rho / N), with floor
sigma^2 rho. Rows inside a guide share sequence, cell type, assay and
validation campaign, so rho is not zero and the effective sample size is nearer
10 than 100.
"""

import os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SE = os.path.join(ROOT, "external", "sota_eval")
RES = os.path.join(ROOT, "results")
SCR = os.path.join(SE, "out")
BENCH = os.path.join(ROOT, "external", "crispr_bulge", "datasets", "Refined_TrueOT.csv")
import csv
import sys

import numpy as np
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, ROOT)
from qcrispr.evaluate import average_precision                        # noqa: E402

NBOOT = 2000
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


class APFast:
    """Exact tie-correct average precision under row multiplicities."""

    def __init__(self, labels, scores):
        order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
        self.order = order
        s = np.asarray(scores, dtype=np.float64)[order]
        self.y = np.asarray(labels, dtype=np.float64)[order]
        self.starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])

    def ap(self, m_sorted):
        cnt = np.add.reduceat(m_sorted, self.starts)
        pos = np.add.reduceat(m_sorted * self.y, self.starts)
        C = np.cumsum(cnt)
        P = np.cumsum(pos)
        total = P[-1]
        if total <= 0:
            return np.nan
        precision = P / C
        recall = P / total
        return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))

    def ap_from_mult(self, m):
        return self.ap(m[self.order])


def pair_boot(labels, a, b, n_boot, seed, alpha, clusters=None):
    """Paired bootstrap of ap(a) - ap(b). clusters resamples groups, not rows."""
    fa, fb = APFast(labels, a), APFast(labels, b)
    n = len(labels)
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    if clusters is None:
        for i in range(n_boot):
            m = np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float64)
            out[i] = fa.ap_from_mult(m) - fb.ap_from_mult(m)
    else:
        keys = list(clusters)
        k = len(keys)
        for i in range(n_boot):
            m = np.zeros(n)
            pick = rng.integers(0, k, k)
            for c in np.bincount(pick, minlength=k).nonzero()[0]:
                m[clusters[keys[c]]] += float(np.bincount(pick, minlength=k)[c])
            out[i] = fa.ap_from_mult(m) - fb.ap_from_mult(m)
    out = out[~np.isnan(out)]
    lo, hi = np.percentile(out, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(out.mean()), float(lo), float(hi), float((out > 0).mean())


# --- data ----------------------------------------------------------------
csv.field_size_limit(1 << 24)
guide_of, bench_guides = [], set()
with open(BENCH, newline="") as f:
    for r in csv.DictReader(f):
        guide_of.append(r["sgRNA"])
        bench_guides.add(r["sgRNA"])
guide_of = np.array(guide_of)

c = np.load("%s/bench_cache.npz" % SCR)
labels, bulges, c2class, keep = c["labels"], c["bulges"], c["their"], c["keep"]

trees = np.load("%s/trueot_crossfit8.predictions.npz" % RES)["predictions"]
seeds = [np.load("%s/%s.predictions.npz" % (RES, s))["predictions"][keep]
         for s in ("deep_graded_fixed", "deep_graded_fixed_s1", "deep_graded_fixed_s2")]
theirs_full = {
    "TL-GRU-Reg": (np.load("%s/out/pred_regression_c_3.npy" % SE).mean(1), 0.535),
    "TL-GRU-Emb-Reg": (np.load("%s/out/pred_regression_c_2.npy" % SE).mean(1), 0.527),
    "TL-GRU-Class": (np.load("%s/out/pred_classification_c_3.npy" % SE).mean(1), 0.522),
    "TL-GRU-Emb-Class": (c2class, 0.498),
}
lab, bul, gid = labels[keep], bulges[keep], guide_of[keep]
theirs = {k: v[0][keep] for k, v in theirs_full.items()}


def r(a):
    return rankdata(a) / len(a)


mine = np.mean([r(trees)] + [r(s) for s in seeds], axis=0)

# --- A. validate the fast path ------------------------------------------
say("VALIDATION OF THE FAST BOOTSTRAP KERNEL")
say("With every multiplicity equal to one the fast kernel must return exactly")
say("what this project's average_precision returns.")
ok = True
checks = dict(theirs)
checks["mine"] = mine
checks["trees"] = trees
for name, sc in checks.items():
    f = APFast(lab, sc)
    fast = f.ap(np.ones(len(lab)))
    slow = average_precision(lab, sc)
    agree = abs(fast - slow) < 1e-12
    ok &= agree
    say("  %-20s fast %.10f  project %.10f  %s"
        % (name, fast, slow, "match" if agree else "MISMATCH"))
if not ok:
    say("  kernel does not agree; refusing to report bootstrap results")
    sys.exit(1)
say("  all agree to 1e-12, so the kernel is exact.")

# --- B. can the benchmark separate their own four variants? --------------
say()
say("CAN THIS BENCHMARK TELL THEIR OWN FOUR VARIANTS APART?")
say("The paper reports 0.535, 0.527, 0.522 and 0.498, a spread of 0.037, and")
say("calls them similar. %d rows, %d positives." % (len(lab), int(lab.sum())))
say()
names = list(theirs)
halves, resolved, total = [], 0, 0
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        d, lo, hi, _ = pair_boot(lab, theirs[names[i]], theirs[names[j]],
                                 NBOOT, 0, 0.05)
        half = 0.5 * (hi - lo)
        halves.append(half)
        total += 1
        clears = lo > 0 or hi < 0
        resolved += int(clears)
        say("  %-17s - %-17s %+.4f [%+.4f,%+.4f] half-width %.4f  %s"
            % (names[i], names[j], d, lo, hi, half,
               "RESOLVED" if clears else "not resolved"))
med = float(np.median(halves))
say()
say("  %d of %d pairs resolved. Median half-width %.4f." % (resolved, total, med))
say("  The benchmark cannot resolve a difference below about %.2f AUPR." % med)
say("  Their reported spread of 0.037 is %.1f times smaller than that."
    % (med / 0.037))
say("  Positives needed to resolve 0.037, assuming 1/sqrt scaling: about %d,"
    % int(100 * (med / 0.037) ** 2))
say("  which is roughly %.0f times this benchmark."
    % ((med / 0.037) ** 2))

# --- C. row level versus sgRNA level ------------------------------------
guides = sorted(set(gid.tolist()))
idx_of = {g: np.flatnonzero(gid == g) for g in guides}
say()
say("POSITIVES PER sgRNA, THE CLUSTERING ROW RESAMPLING IGNORES")
for g in sorted(guides, key=lambda g: -int(lab[idx_of[g]].sum())):
    say("  %-26s %7d rows %4d positives"
        % (g, len(idx_of[g]), int(lab[idx_of[g]].sum())))

say()
say("MY ENSEMBLE AGAINST EACH OF THEIRS, BOTH UNCERTAINTY MODELS")
say("%d resamples each." % NBOOT)
say()
for name, sc in theirs.items():
    d, lo, hi, w = pair_boot(lab, mine, sc, NBOOT, 0, 0.05)
    cd, clo, chi, cw = pair_boot(lab, mine, sc, NBOOT, 0, 0.05, clusters=idx_of)
    say("  %s   mine %.4f   theirs %.4f" % (name, average_precision(lab, mine),
                                            average_precision(lab, sc)))
    say("    row level    %+.4f [%+.4f,%+.4f]  half %.4f  %5.1f%%  %s"
        % (d, lo, hi, 0.5 * (hi - lo), w * 100,
           "clears zero" if (lo > 0 or hi < 0) else "contains zero"))
    say("    sgRNA level  %+.4f [%+.4f,%+.4f]  half %.4f  %5.1f%%  %s"
        % (cd, clo, chi, 0.5 * (chi - clo), cw * 100,
           "clears zero" if (clo > 0 or chi < 0) else "contains zero"))
    say("    the honest interval is %.1f times wider"
        % ((0.5 * (chi - clo)) / max(1e-9, 0.5 * (hi - lo))))
    say()

# --- D. combining the two families --------------------------------------
best_name = max(theirs, key=lambda k: average_precision(lab, theirs[k]))
best = theirs[best_name]
pool = np.mean([r(v) for v in theirs.values()], axis=0)
cands = {
    "mine + their best": 0.5 * r(mine) + 0.5 * r(best),
    "mine + their pool": 0.5 * r(mine) + 0.5 * r(pool),
    "all eight components": np.mean(
        [r(trees)] + [r(s) for s in seeds] + [r(v) for v in theirs.values()], axis=0),
}
say("COMBINING THE TWO FAMILIES")
say("Equal-weight rank averages, nothing fitted. Their best is %s." % best_name)
say("The decision to try this came from a rank correlation measured on these")
say("same rows, so it is test-set-informed even though the rule fits nothing.")
say()
say("  %-24s %8s" % ("model", "AUPR"))
say("  %-24s %8.4f" % ("mine", average_precision(lab, mine)))
say("  %-24s %8.4f" % ("their best", average_precision(lab, best)))
say("  %-24s %8.4f" % ("their four pooled", average_precision(lab, pool)))
for name, sc in cands.items():
    say("  %-24s %8.4f" % (name, average_precision(lab, sc)))
alpha = 0.05 / (len(cands) * 2)
say()
say("Bonferroni over %d comparisons gives alpha %.4f." % (len(cands) * 2, alpha))
say("Both uncertainty models shown; the sgRNA one is the one to believe.")
say()
for name, sc in cands.items():
    for ref_name, ref in (("their best", best), ("mine", mine)):
        d, lo, hi, w = pair_boot(lab, sc, ref, NBOOT, 0, alpha)
        cd, clo, chi, cw = pair_boot(lab, sc, ref, NBOOT, 0, alpha, clusters=idx_of)
        say("  %-22s vs %-10s row   %+.4f [%+.4f,%+.4f] %5.1f%%  %s"
            % (name, ref_name, d, lo, hi, w * 100,
               "CLEARS ZERO" if (lo > 0 or hi < 0) else "contains zero"))
        say("  %-22s %13s sgRNA %+.4f [%+.4f,%+.4f] %5.1f%%  %s"
            % ("", "", cd, clo, chi, cw * 100,
               "CLEARS ZERO" if (clo > 0 or chi < 0) else "contains zero"))
    say()

say("spearman, mine against each of theirs:")
for name, sc in theirs.items():
    say("  %-20s %+.4f" % (name, spearmanr(mine, sc).statistic))

with open("%s/statistics.txt" % RES, "w") as f:
    f.write("\n".join(lines) + "\n")
say()
say("STATSDONE")
