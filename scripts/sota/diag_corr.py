"""Why is my model negatively correlated with their regression variants?

A global Spearman of -0.45 against a model with the same AUPR is only possible
if the disagreement sits in the negatives. If so, the models agree about which
sites are dangerous and disagree about the ordering of everything else, which
is worth stating because it is why combining them helps.

The alternative is that the regression scores are oriented the wrong way, which
would show up as the inverted score scoring better.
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


c = np.load("%s/bench_cache.npz" % SCR)
labels, bulges, c2class, keep = c["labels"], c["bulges"], c["their"], c["keep"]
trees = np.load("%s/trueot_crossfit8.predictions.npz" % RES)["predictions"]
seeds = [np.load("%s/%s.predictions.npz" % (RES, s))["predictions"][keep]
         for s in ("deep_graded_fixed", "deep_graded_fixed_s1", "deep_graded_fixed_s2")]
theirs = {
    "TL-GRU-Reg": np.load("%s/out/pred_regression_c_3.npy" % SE).mean(1)[keep],
    "TL-GRU-Emb-Reg": np.load("%s/out/pred_regression_c_2.npy" % SE).mean(1)[keep],
    "TL-GRU-Class": np.load("%s/out/pred_classification_c_3.npy" % SE).mean(1)[keep],
    "TL-GRU-Emb-Class": c2class[keep],
}
lab = labels[keep]


def r(a):
    return rankdata(a) / len(a)


mine = np.mean([r(trees)] + [r(s) for s in seeds], axis=0)
pos, neg = lab == 1, lab == 0

print("ORIENTATION CHECK: does inverting their score score better?")
for name, sc in theirs.items():
    print("  %-18s as given %.4f   inverted %.6f"
          % (name, average_precision(lab, sc), average_precision(lab, -sc)))

print()
print("SCORE DISTRIBUTIONS")
for name, sc in list(theirs.items()) + [("mine", mine)]:
    q = np.percentile(sc, [0, 50, 99, 99.9, 100])
    print("  %-18s min %.4g  median %.4g  p99 %.4g  p99.9 %.4g  max %.4g"
          % (name, q[0], q[1], q[2], q[3], q[4]))
    print("  %-18s mean rank of the %d positives: %.4f (1.0 = top)"
          % ("", pos.sum(), float(np.mean(rankdata(sc)[pos] / len(sc)))))

print()
print("SPEARMAN WITH MINE, SPLIT BY LABEL")
print("  %-18s %10s %10s %10s" % ("their variant", "all rows", "positives", "negatives"))
for name, sc in theirs.items():
    a = spearmanr(mine, sc).statistic
    p = spearmanr(mine[pos], sc[pos]).statistic
    g = spearmanr(mine[neg], sc[neg]).statistic
    print("  %-18s %+10.4f %+10.4f %+10.4f" % (name, a, p, g))

print()
print("DO THEY AGREE ON THE TOP OF THE RANKING?")
print("overlap of the top-k scoring rows, and positives captured")
for k in (100, 1000, 10000):
    print("  k = %d" % k)
    mt = set(np.argsort(-mine)[:k].tolist())
    for name, sc in theirs.items():
        tt = set(np.argsort(-sc)[:k].tolist())
        inter = len(mt & tt)
        print("    %-18s shared %6d of %d (%.1f%%)   their positives in top-k %3d   mine %3d"
              % (name, inter, k, 100.0 * inter / k,
                 int(lab[np.argsort(-sc)[:k]].sum()),
                 int(lab[np.argsort(-mine)[:k]].sum())))
print("DIAGDONE")
