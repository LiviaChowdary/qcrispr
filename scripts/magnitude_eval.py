"""Can the published models predict HOW MUCH editing, not just where?

Kaufmann et al. 2026 (PMID 42503868) report correlation between prediction
scores and indel frequency as "weak to moderate" across all 14 tools. This
reproduces that on the contamination-free CRISPRoffT subset with proper
clustering, which is the gap a magnitude model would have to close.

Design: units are inconsistent across source studies (LAM-HTGTS reports values
above 100, evidently junction counts), so correlation is computed WITHIN each
(guide, technology) group, where the unit is necessarily consistent. Groups need
at least MIN_N sites carrying a magnitude value. Aggregated across groups with a
cluster-robust interval, groups as the unit.
"""
import csv, glob, json, os, sys
import numpy as np
from collections import defaultdict
from scipy.stats import spearmanr, t as tdist, wilcoxon

if len(sys.argv) < 4:
    raise SystemExit(
        "usage: magnitude_eval.py <allframe.txt> <panels.json> <predictions_dir>\n"
        "  allframe.txt     CRISPRoffT full table (not redistributable, see\n"
        "                   external/crisproffT/README.md)\n"
        "  panels.json      {panel name: [guide, ...]} from sg_rna_lists.csv\n"
        "  predictions_dir  reference.npz plus pred_*.npy from run_variants.py")
RAW, PANELS, PREDS = sys.argv[1], sys.argv[2], sys.argv[3]
MIN_N = 5
csv.field_size_limit(10 ** 9)

def norm20(s):
    s = "".join(c for c in (s or "").strip().upper() if c in "ACGTN")
    return s[:20] if len(s) >= 20 else ""
def cs(s): return "".join(c for c in (s or "").strip().upper() if c in "ACGT")
def num(s):
    s = (s or "").strip()
    if s in ("", "NULL", "NA", "-", "nan"): return None
    try: return float(s.replace("%", "").replace(",", ""))
    except ValueError: return None

panels = json.load(open(PANELS))
train = {norm20(g) for k in ("CHANGE-seq","GUIDE-seq","New GUIDE-seq")
         for g in panels.get(k, [])} - {""}
assert len(train) == 110, len(train)
NON_NUC_TECH = {"ABE-Digenome-seq","PEAC-seq","TAPE-seq"}
NON_NUC_CAS = {"PE2","PE3","PE3b","ABE7.10","BE3","BE4max","Sniper ABE7.10",
               "ABE8e","ABEmax","AncBE4max","PE4","PE5","PEmax"}

def stream():
    """Exactly the shortlist filter, in file order, now carrying magnitude."""
    for r in csv.DictReader(open(RAW, newline="", encoding="utf-8",
                                 errors="replace"), delimiter="\t"):
        if (r.get("Technology") or "").strip() in NON_NUC_TECH: continue
        if (r.get("Cas9_type") or "").strip() in NON_NUC_CAS: continue
        if "off" not in (r.get("Identity") or "").lower(): continue
        val = (r.get("Validation") or "").strip().upper()
        if val not in ("TRUE","FALSE"): continue
        if (r.get("Bulge") or "").strip().upper() not in ("NULL",""): continue
        g = norm20(r.get("Guide_sequence")); proto = cs(r.get("Protospacer_sequence"))
        pam = cs(r.get("PAM"))
        if not g or len(proto) != 20 or len(pam) != 3: continue
        gs = g.replace("N","")
        if len(gs) != 20: continue
        if sum(1 for a,b in zip(gs, proto) if a != b) > 10: continue
        yield g, (1 if val=="TRUE" else 0), (r.get("Technology") or "").strip(), \
              num(r.get("Indel_accu%"))

pos = defaultdict(int)
for g, lab, _t, _m in stream(): pos[g] += lab
clean = {g for g in pos if pos[g] > 0} - train

G, L, T, M = [], [], [], []
for g, lab, tech, mag in stream():
    if g not in clean: continue
    G.append(g); L.append(lab); T.append(tech); M.append(np.nan if mag is None else mag)
G = np.array(G); L = np.array(L); T = np.array(T); M = np.array(M, dtype=float)
print("shortlist rows rebuilt: %d  positives %d  guides %d" % (len(L), L.sum(), len(set(G))))

ref = np.load(os.path.join(PREDS, "reference.npz"), allow_pickle=True)
assert len(ref["labels"]) == len(L), "length mismatch %d vs %d" % (len(ref["labels"]), len(L))
assert np.array_equal(ref["labels"].astype(int), L), "LABEL ORDER MISMATCH, predictions do not align"
print("alignment with saved predictions: labels identical, order verified\n")

scores = {"CFD": ref["cfd"], "their ensemble": ref["ensemble"]}
for f in sorted(glob.glob(os.path.join(PREDS, "pred_*.npy"))):
    v = np.load(f); v = v.mean(1) if v.ndim == 2 else v
    scores[os.path.basename(f).replace("pred_","").replace(".npy","")] = v

has = ~np.isnan(M)
print("rows with a magnitude value: %d / %d (%.1f%%)" % (has.sum(), len(M), 100.0*has.sum()/len(M)))
print("  of positives: %d / %d" % ((has & (L==1)).sum(), (L==1).sum()))

groups = []
for g in np.unique(G):
    for t in np.unique(T[G==g]):
        sel = (G==g) & (T==t) & has
        if sel.sum() >= MIN_N and np.unique(M[sel]).size >= 3:
            groups.append(sel)
print("\n(guide, technology) groups with >=%d magnitude values and >=3 distinct: %d"
      % (MIN_N, len(groups)))
print("  sites covered: %d   median group size: %d"
      % (sum(s.sum() for s in groups),
         int(np.median([s.sum() for s in groups])) if groups else 0))
if not groups:
    raise SystemExit("no usable groups")

def report(name, rhos):
    rhos = np.asarray([r for r in rhos if np.isfinite(r)])
    se = rhos.std(ddof=1)/np.sqrt(len(rhos))
    lo = rhos.mean()-tdist.ppf(0.975,len(rhos)-1)*se
    hi = rhos.mean()+tdist.ppf(0.975,len(rhos)-1)*se
    return ("%-20s n=%-3d mean rho %+.3f  95%% CI [%+.3f,%+.3f]  median %+.3f  "
            "groups rho>0.5: %d/%d"
            % (name, len(rhos), rhos.mean(), lo, hi, np.median(rhos),
               int((rhos>0.5).sum()), len(rhos)))

print("\n=== within-group Spearman of prediction vs indel magnitude ===")
R = {}
for k in sorted(scores, key=lambda x: (x!="CFD", x)):
    rhos = [spearmanr(scores[k][s], M[s]).statistic for s in groups]
    R[k] = np.array([r if np.isfinite(r) else np.nan for r in rhos])
    print("  " + report(k, rhos))

print("\n=== same, restricted to validated TRUE sites only ===")
tgroups = []
for g in np.unique(G):
    for t in np.unique(T[G==g]):
        sel = (G==g) & (T==t) & has & (L==1)
        if sel.sum() >= MIN_N and np.unique(M[sel]).size >= 3:
            tgroups.append(sel)
print("  groups: %d   sites: %d" % (len(tgroups), sum(s.sum() for s in tgroups)))
for k in sorted(scores, key=lambda x: (x!="CFD", x)):
    if not tgroups: break
    rhos = [spearmanr(scores[k][s], M[s]).statistic for s in tgroups]
    print("  " + report(k, rhos))

print("\n=== for contrast: the same models at DETECTION on these groups ===")
def ap(y,s):
    o=np.argsort(-s,kind="stable"); y,s=y[o],s[o]
    last=np.r_[np.flatnonzero(s[1:]!=s[:-1]),len(s)-1]
    tp=np.cumsum(y)[last]
    return float(np.sum(np.diff(np.r_[0.0,tp/y.sum()])*(tp/(last+1))))
for k in ("CFD","their ensemble"):
    aps=[ap(L[s],scores[k][s]) for s in groups if L[s].sum()>0 and L[s].sum()<s.sum()]
    print("  %-20s mean AP %.3f over %d groups" % (k, np.mean(aps), len(aps)))
np.savez(os.path.join(PREDS, "magnitude_eval.npz"), G=G, L=L, T=T, M=M,
         **{("rho_"+k.replace(" ","_")): R[k] for k in R})
print("\nsaved %s" % os.path.join(PREDS, "magnitude_eval.npz"))
