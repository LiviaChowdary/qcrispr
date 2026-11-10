import os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SE = os.path.join(ROOT, "external", "sota_eval")
RES = os.path.join(ROOT, "results")
SCR = os.path.join(SE, "out")
BENCH = os.path.join(ROOT, "external", "crispr_bulge", "datasets", "Refined_TrueOT.csv")
import glob
import pickletools
import sys

base = ("" + SE + "/repo/files/bulges/1_folds/"
        "5_revision_ensemble_*_exclude_RHAMPseq_continue_from_change_seq/read_ts_0/"
        "cleavage_models/aligned/FullGUIDEseq/*/c_*/ln_x_plus_one_trans/model_fold_0.pkl")
paths = sorted(glob.glob(base))
print("pickles found:", len(paths))
allg = {}
bad = []
for p in paths:
    with open(p, "rb") as f:
        data = f.read()
    names, pend = [], []
    for op, arg, pos in pickletools.genops(data):
        if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE"):
            pend.append(arg)
        elif op.name == "STACK_GLOBAL":
            if len(pend) >= 2:
                names.append((pend[-2], pend[-1]))
        elif op.name == "GLOBAL":
            names.append(tuple(str(arg).split(" ")))
        elif op.name in ("INST", "OBJ", "EXT1", "EXT2", "EXT4"):
            bad.append((p, op.name, arg))
    for n in names:
        allg.setdefault(n, 0)
        allg[n] += 1
    tag = "/".join(p.split("/")[-4:-2])
    print("  %-26s %5d bytes  %s" % (tag, len(data), sorted(set(names))))
print()
print("UNIQUE GLOBALS ACROSS ALL PICKLES:")
for n, c in sorted(allg.items()):
    print("   %-60s x%d" % (".".join(n), c))
print()
print("dangerous opcodes:", bad if bad else "none")
mods = {n[0] for n in allg}
outside = {m for m in mods if not m.startswith("OT_deep_score_src")}
print("modules outside OT_deep_score_src:", outside if outside else "none")
print("INSPECTDONE")
