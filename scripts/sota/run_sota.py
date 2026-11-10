"""Run the published Yaish & Orenstein GRU-Embd ensemble on Refined TrueOT.

Safety: their Model.load_model_instance calls pickle.load on a file from a
cloned third-party repo. We do not use it. We unpickle with an allowlist of
exactly the two globals the opcode stream references, and we scan the .h5
architecture for Lambda layers (which can carry marshalled bytecode) before
Keras deserializes it.
"""

import os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SE = os.path.join(ROOT, "external", "sota_eval")
RES = os.path.join(ROOT, "results")
SCR = os.path.join(SE, "out")
BENCH = os.path.join(ROOT, "external", "crispr_bulge", "datasets", "Refined_TrueOT.csv")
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
    ("OT_deep_score_src.general_utilities", "Model_task"),
}


class Restricted(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(
                "refusing to construct {}.{} from a downloaded pickle".format(module, name))
        return super().find_class(module, name)


def scan_h5(path):
    """Reject an architecture that can carry executable payload."""
    with h5py.File(path, "r") as f:
        cfg = f.attrs.get("model_config")
    if cfg is None:
        raise RuntimeError("no model_config in {}".format(path))
    if isinstance(cfg, bytes):
        cfg = cfg.decode("utf8")
    parsed = json.loads(cfg)
    blob = json.dumps(parsed)
    for bad in ("Lambda", "function", "module_name", "pyfunc"):
        if bad in blob:
            raise RuntimeError("architecture mentions {!r}; refusing to load".format(bad))
    layers = [l.get("class_name") for l in parsed["config"]["layers"]]
    return layers


def load_instance(stem):
    with open(stem + ".pkl", "rb") as f:
        inst = Restricted(io.BytesIO(f.read())).load()
    layers = scan_h5(stem + ".h5")
    print("  layers:", layers, flush=True)
    inst.load(stem)
    return inst


def main():
    from OT_deep_score_src.general_utilities import Encoding_type, Padding_type
    from OT_deep_score_src.predict_utilities import predict

    bench = BENCH
    df = pd.read_csv(bench)
    print("benchmark rows:", len(df), "positives:", int(df["label"].sum()), flush=True)

    tmpl = os.path.join(
        REPO, "files/bulges/1_folds",
        "5_revision_ensemble_{}_exclude_RHAMPseq_continue_from_change_seq",
        "read_ts_0/cleavage_models/aligned/FullGUIDEseq/classification/c_2",
        "ln_x_plus_one_trans/model_fold_0")

    chunk = 40000
    preds = np.zeros((len(df), 5), dtype=np.float64)
    for m in range(5):
        stem = tmpl.format(m)
        print("model", m, flush=True)
        inst = load_instance(stem)
        for start in range(0, len(df), chunk):
            part = df.iloc[start:start + chunk].copy()
            y = predict(
                test_dataset_df=part, model=inst,
                include_distance_feature=False, include_sequence_features=True,
                include_gmt_score=False, include_nuclea_seq_score=False,
                padding_type=Padding_type.GAP, aligned=True,
                bulges=True, encoding_type=Encoding_type.ONE_HOT,
                flat_encoding=False)
            y = np.asarray(y).reshape(-1)
            preds[start:start + len(part), m] = y
            print("   rows {}-{} done".format(start, start + len(part)), flush=True)
        del inst

    keep = ["sgRNA", "chrom", "Align.strand", "Align.chromStart",
            "Align.off-target", "Align.sgRNA", "Align.#Mismatches",
            "Align.#Bulges", "label"]
    out = df[keep].copy()
    for m in range(5):
        out["pred_component_{}".format(m)] = preds[:, m]
    out["pred_averege_ensemble"] = preds.mean(axis=1)
    outdir = os.path.join(SE, "out")
    os.makedirs(outdir, exist_ok=True)
    dest = os.path.join(outdir, "sota_predictions.csv")
    out.to_csv(dest, index=False)
    print("wrote", dest, flush=True)
    print("SOTARUNDONE", flush=True)


main()
