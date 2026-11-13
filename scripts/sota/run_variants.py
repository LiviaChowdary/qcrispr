"""Run the four published variants on a benchmark (Refined TrueOT by default).

Paper (Figure 4D, doi:10.1093/nar/gkae428) reports, on all 354,352 rows:
  TL-GRU-Reg       0.535   regression/c_3
  TL-GRU-Emb-Reg   0.527   regression/c_2
  TL-GRU-Class     0.522   classification/c_3
  TL-GRU-Emb-Class 0.498   classification/c_2

All four are listed so the published ensemble can be rebuilt on any benchmark
QC_BENCH points at, not just the one c_2 was first measured on.

Loading uses an allowlisting unpickler. All 20 pickles were disassembled first:
the only globals are C_2, C_3 and Model_task, all in OT_deep_score_src.
"""

import os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SE = os.path.join(ROOT, "external", "sota_eval")
RES = os.path.join(ROOT, "results")
SCR = os.path.join(SE, "out")
BENCH = os.environ.get("QC_BENCH") or os.path.join(
    ROOT, "external", "crispr_bulge", "datasets", "Refined_TrueOT.csv")
import io
import json
import os
import pickle
import sys

REPO = os.path.join(SE, "repo")
sys.path.insert(0, os.path.join(SE, "stubs"))
sys.path.insert(0, REPO)

import h5py                                       # noqa: E402
import numpy as np                                # noqa: E402
import pandas as pd                               # noqa: E402

ALLOWED = {
    ("OT_deep_score_src.nn_models", "C_2"),
    ("OT_deep_score_src.nn_models", "C_3"),
    ("OT_deep_score_src.general_utilities", "Model_task"),
}


class Restricted(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError("refusing %s.%s" % (module, name))
        return super().find_class(module, name)


def scan_h5(path):
    with h5py.File(path, "r") as f:
        cfg = f.attrs.get("model_config")
    if cfg is None:
        raise RuntimeError("no model_config in %s" % path)
    if isinstance(cfg, bytes):
        cfg = cfg.decode("utf8")
    parsed = json.loads(cfg)
    blob = json.dumps(parsed)
    for bad in ("Lambda", "function", "module_name", "pyfunc"):
        if bad in blob:
            raise RuntimeError("architecture mentions %r; refusing" % bad)
    return [l.get("class_name") for l in parsed["config"]["layers"]]


def load_instance(stem):
    with open(stem + ".pkl", "rb") as f:
        inst = Restricted(io.BytesIO(f.read())).load()
    print("   layers:", scan_h5(stem + ".h5"), flush=True)
    inst.load(stem)
    return inst


def main():
    from OT_deep_score_src.general_utilities import Encoding_type, Padding_type
    from OT_deep_score_src.predict_utilities import predict

    bench = BENCH
    df = pd.read_csv(bench)
    print("rows", len(df), "positives", int(df["label"].sum()), flush=True)

    tmpl = os.path.join(
        REPO, "files/bulges/1_folds",
        "5_revision_ensemble_{m}_exclude_RHAMPseq_continue_from_change_seq",
        "read_ts_0/cleavage_models/aligned/FullGUIDEseq/{head}/{arch}",
        "ln_x_plus_one_trans/model_fold_0")

    variants = [("regression", "c_3", "TL-GRU-Reg", 0.535),
                ("regression", "c_2", "TL-GRU-Emb-Reg", 0.527),
                ("classification", "c_3", "TL-GRU-Class", 0.522),
                ("classification", "c_2", "TL-GRU-Emb-Class", 0.498)]
    # QC_VARIANTS="classification/c_3,regression/c_2" scores a subset, so the
    # variants can be split across processes instead of run end to end.
    want = os.environ.get("QC_VARIANTS")
    if want:
        keep = {w.strip() for w in want.split(",") if w.strip()}
        variants = [v for v in variants if "%s/%s" % (v[0], v[1]) in keep]
        if not variants:
            raise SystemExit("QC_VARIANTS matched nothing: %r" % want)

    outdir = os.environ.get("QC_OUT") or os.path.join(SE, "out")
    os.makedirs(outdir, exist_ok=True)
    chunk = 40000
    for head, arch, label, reported in variants:
        print("\n=== %s  (%s/%s), paper reports %.3f" % (label, head, arch, reported), flush=True)
        preds = np.zeros((len(df), 5))
        for m in range(5):
            stem = tmpl.format(m=m, head=head, arch=arch)
            print("  member", m, flush=True)
            inst = load_instance(stem)
            for s in range(0, len(df), chunk):
                part = df.iloc[s:s + chunk].copy()
                y = predict(
                    test_dataset_df=part, model=inst,
                    include_distance_feature=False, include_sequence_features=True,
                    include_gmt_score=False, include_nuclea_seq_score=False,
                    padding_type=Padding_type.GAP, aligned=True,
                    bulges=True, encoding_type=Encoding_type.ONE_HOT,
                    flat_encoding=False)
                preds[s:s + len(part), m] = np.asarray(y).reshape(-1)
            del inst
        dest = os.path.join(outdir, "pred_%s_%s.npy" % (head, arch))
        np.save(dest, preds)
        print("  wrote", dest, flush=True)
    print("VARIANTSDONE", flush=True)


main()
