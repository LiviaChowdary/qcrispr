"""Command line interface.

    python -m qcrispr.cli demo-genome
    python -m qcrispr.cli candidates --top 20
    python -m qcrispr.cli solve --k 3 --n 14 --p 3
    python -m qcrispr.cli benchmark --instances 8 --n 12 --k 3
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np

from .design import collect_candidates, prefilter
from .offtarget import GenomeIndex
from .qubo import build_guide_qubo
from .scoring import MismatchModel, load_cfd_model
from .sequence import make_demo_genome, read_fasta, write_fasta
from .solvers import (
    SolverResult,
    brute_force,
    constrained_annealing,
    feasible_spectrum,
    greedy,
    qaoa,
    rank_of,
    repair_to_cardinality,
    simulated_annealing,
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GENOME = ROOT / "data" / "demo_genome.fa"
DEFAULT_PLANTED = ROOT / "data" / "demo_planted.tsv"
DEFAULT_RESULTS = ROOT / "results" / "benchmark.tsv"

PLANTED_COLUMNS = (
    "guide", "chrom", "start", "site_start", "strand", "protospacer", "pam",
    "mismatches", "bulge",
)
BENCHMARK_COLUMNS = (
    "instance", "n", "k", "solver", "p", "energy", "optimum", "gap", "matched",
    "weight", "feasible_mass", "seconds",
)


DEFAULT_CFD_MISMATCH = ROOT / "data" / "cfd_mismatch.tsv"
DEFAULT_CFD_PAM = ROOT / "data" / "cfd_pam.tsv"


def _load_model(args) -> MismatchModel | None:
    """Prefer the published CFD tables; fall back only if they are absent.

    Returning None means the parameterised model in scoring.py is used, which
    is a development convenience and not a substitute for the real weights.
    """
    if getattr(args, "parameterised", False):
        return None
    mismatch = Path(args.cfd_weights)
    pam = Path(args.cfd_pam)
    if mismatch.exists() and pam.exists():
        return load_cfd_model(mismatch, pam)
    return None


def _describe_model(model: MismatchModel | None) -> str:
    if model is None or not model.is_published:
        return "scoring: PARAMETERISED weights (not published CFD)"
    return f"scoring: published CFD tables ({len(model.table)} weights)"


def _build_index(args) -> GenomeIndex:
    records = read_fasta(args.genome)
    return GenomeIndex(records)


def _candidate_pool(args, index: GenomeIndex):
    model = _load_model(args)
    print(_describe_model(model))
    return collect_candidates(
        index,
        args.chrom,
        args.start,
        args.end,
        max_mismatches=args.max_mismatches,
        model=model,
        locus_window=args.locus_window,
        max_bulges=args.max_bulges_search,
    )


def cmd_demo_genome(args) -> None:
    seq, planted = make_demo_genome(
        length=args.length,
        seed=args.seed,
        target_start=args.target_start,
        target_len=args.target_len,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_fasta(out, {"demo_chr": seq})

    planted_path = Path(args.planted)
    with open(planted_path, "w") as fh:
        fh.write("\t".join(PLANTED_COLUMNS) + "\n")
        for row in planted:
            fh.write("\t".join(str(row[c]) for c in PLANTED_COLUMNS) + "\n")

    print(f"genome   {out}  ({len(seq):,} bp, seed {args.seed})")
    print(f"planted  {planted_path}  ({len(planted)} off-target sites)")
    print(
        f"target window  demo_chr:{args.target_start}-"
        f"{args.target_start + args.target_len}"
    )


def _candidate_table(title: str, rows) -> None:
    print(f"\n{title}")
    print(
        f"{'guide':>22}  {'locus':>18}  {'burden':>8}  "
        f"{'worst':>8}  {'n_off':>5}  {'loci':>5}  {'eff':>5}"
    )
    for c in rows:
        print(
            f"{c.spacer:>22}  {c.label:>18}  {c.burden:8.4f}  "
            f"{c.worst_offtarget:8.4f}  {len(c.offtargets):5d}  "
            f"{len(c.loci):5d}  {c.efficiency:5.2f}"
        )


def cmd_candidates(args) -> None:
    index = _build_index(args)
    pool = _candidate_pool(args, index)
    pool.sort(key=lambda c: (c.burden, -c.efficiency))
    print(f"indexed {len(index):,} protospacers across {len(index.records)} record(s)")
    print(f"{len(pool)} NGG candidates in {args.chrom}:{args.start}-{args.end}")

    zero = sum(1 for c in pool if c.burden == 0.0)
    total_off = sum(len(c.offtargets) for c in pool)
    all_loci = set().union(*(c.loci for c in pool)) if pool else set()
    shared = sum(
        1
        for i, a in enumerate(pool)
        for b in pool[i + 1 :]
        if a.loci & b.loci
    )
    print(
        f"{total_off} off-target hits over {len(all_loci)} distinct loci; "
        f"{zero} candidates with zero burden; {shared} colliding pairs"
    )

    _candidate_table("lowest burden (best guides)", pool[: args.top])
    _candidate_table("highest burden (worst guides)", pool[-args.top :][::-1])


def cmd_dataset(args) -> None:
    """Join measured CHANGE-seq reads onto the enumerated candidate sites."""
    from .data import build_dataset

    dataset = build_dataset(args.candidates, args.measured, out_path=args.out)
    print(dataset.summary(args.threshold))
    print(
        f"{dataset.dropped_unmatched:,} measured sites had no candidate row and "
        f"were dropped; those need bulge-aware enumeration to be scoreable at all"
    )
    print(f"wrote {args.out}")


def cmd_evaluate(args) -> None:
    """Cross-validate the model against published CFD, split by guide."""
    from .data import load_dataset
    from .evaluate import run_evaluation, write_results
    from .features import categorical_mask, cfd_column, feature_names, featurize

    dataset = load_dataset(args.dataset)
    model = load_cfd_model(args.cfd_weights, args.cfd_pam)
    extended = not args.basic_features
    names = feature_names(extended)
    print(dataset.summary(args.threshold))
    print(
        f"featurising {len(dataset):,} rows x {len(names)} features "
        f"({'with' if extended else 'without'} per-position mismatch identity)"
    )

    matrix = featurize(dataset, model, extended=extended)
    cfd = cfd_column(matrix).astype(np.float64)
    categorical = categorical_mask(extended)
    print(
        f"feature matrix {matrix.shape}, {matrix.nbytes / 1e6:.0f} MB, "
        f"{int(categorical.sum())} categorical\n"
    )

    reports = run_evaluation(
        dataset,
        matrix,
        cfd,
        n_folds=args.folds,
        threshold=args.threshold,
        seed=args.seed,
        max_iter=args.max_iter,
        categorical_features=categorical if categorical.any() else None,
    )
    print()
    for report in reports.values():
        print(report.summary())
    write_results(reports, args.out)
    print(f"\nwrote {args.out}")


def _make_stage(objective: str, max_iter: int, min_samples_leaf: int, seed: int):
    """A stage estimator plus the function that reads a ranking out of it.

    The labels are binary, so squared error fits the conditional mean and log
    loss fits the conditional probability. Both produce a ranking, and at an
    imbalance near 1:3,500 it is not obvious which ranks better. That is a
    question for the paired bootstrap, not for taste, so both are selectable
    and the default is the one the published numbers used.
    """
    from sklearn.ensemble import (
        HistGradientBoostingClassifier,
        HistGradientBoostingRegressor,
    )

    common = dict(
        max_iter=max_iter,
        learning_rate=0.1,
        max_leaf_nodes=63,
        min_samples_leaf=min_samples_leaf,
        l2_regularization=1.0,
        random_state=seed,
    )
    if objective == "logloss":
        return (
            HistGradientBoostingClassifier(**common),
            lambda fitted, x: fitted.predict_proba(x)[:, 1],
        )
    return HistGradientBoostingRegressor(**common), lambda fitted, x: fitted.predict(x)


def _crossfit_stage_one(
    x_train,
    y_train,
    train_guides,
    x_ft,
    ft_guides,
    full_scores,
    n_folds: int,
    objective: str,
    max_iter: int,
    seed: int,
):
    """Out-of-fold stage-one scores for the cellular rows.

    Stage two takes stage one's score as an input feature. In the single-assay
    configuration stage one has already trained on all 72 of stage two's
    guides, so that feature is an in-sample prediction: it looks more reliable
    while stage two is fitting than it will be on the benchmark, where every
    guide is unseen. Stage two then learns to trust it more than it deserves.

    This is ordinary stacking leakage and the fix is the ordinary one. Each
    shared guide is assigned a fold, stage one is refitted without that fold's
    guides, and only that fold's cellular rows are scored with it, so no row
    is ever scored by a model that trained on its guide. Rows whose guide
    stage one never saw are already out-of-sample and keep the full model's
    score.

    Note this is not test-set leakage. Benchmark guides are excluded from both
    sources throughout, so the reported number was never inflated by it. An
    optimistic feature during training is expected to cost accuracy at test
    time rather than add it.
    """
    from .evaluate import guide_folds

    out = full_scores.copy()
    shared = sorted(set(ft_guides.tolist()) & set(train_guides.tolist()))
    if not shared or n_folds < 2:
        return out

    print(f"  cross-fitting the stage-one feature over {len(shared)} shared "
          f"guides in {n_folds} folds")
    for fold_index, fold in enumerate(guide_folds(len(shared), n_folds, seed), 1):
        held = [shared[i] for i in fold]
        ft_mask = np.isin(ft_guides, held)
        if not ft_mask.any():
            continue
        train_mask = ~np.isin(train_guides, held)
        estimator, score_fn = _make_stage(objective, max_iter, 50, seed)
        estimator.fit(x_train[train_mask], y_train[train_mask].astype(np.float64))
        out[ft_mask] = score_fn(estimator, x_ft[ft_mask])
        print(f"    fold {fold_index}: held out {len(held)} guides, "
              f"rescored {int(ft_mask.sum()):,} cellular rows")
    return out


def _benchmark_subsets(bulges: np.ndarray) -> dict:
    """The three subsets every TrueOT table reports, defined in one place."""
    return {
        "all": np.ones(bulges.size, dtype=bool),
        "bulge only": bulges > 0,
        "mismatch only": bulges == 0,
    }


def _score_table(labels, predictions, cfd, bulges, n_boot: int, seed: int):
    """Print the CFD-versus-model table and return its rows.

    Shared by `trueot`, which has just trained, and `rescore`, which reads a
    saved prediction file. Two copies of this would drift, and a metric fix
    applied to one of them would silently leave the other reporting the old
    numbers.
    """
    from .evaluate import bootstrap_average_precision

    rows: list[tuple] = []
    print()
    print(
        f"{'subset':>14}  {'n':>8}  {'active':>7}  {'CFD AUPR':>22}  "
        f"{'model AUPR':>22}"
    )
    for name, mask in _benchmark_subsets(bulges).items():
        if labels[mask].sum() == 0:
            continue
        cfd_score, cfd_low, cfd_high = bootstrap_average_precision(
            labels[mask], cfd[mask], n_boot=n_boot, seed=seed
        )
        model_score, model_low, model_high = bootstrap_average_precision(
            labels[mask], predictions[mask], n_boot=n_boot, seed=seed
        )
        rows.append(
            (name, int(mask.sum()), int(labels[mask].sum()), cfd_score, model_score)
        )
        print(
            f"{name:>14}  {int(mask.sum()):>8,}  {int(labels[mask].sum()):>7}  "
            f"{cfd_score:7.4f} [{cfd_low:.4f},{cfd_high:.4f}]  "
            f"{model_score:7.4f} [{model_low:.4f},{model_high:.4f}]"
        )
    return rows


def cmd_rescore(args) -> None:
    """Recompute a benchmark table from saved predictions, without retraining.

    The reason this exists: the AUPR implementation was found to mishandle
    tied scores, and the models tie heavily. Recomputing ten tables by
    retraining would have cost hours and introduced the chance of a
    configuration drifting between the original run and the rerun.
    """
    data = np.load(args.predictions)
    rows = _score_table(
        data["labels"].astype(np.int8),
        data["predictions"].astype(np.float64),
        data["cfd"].astype(np.float64),
        data["bulges"],
        args.bootstrap,
        args.seed,
    )
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as handle:
            handle.write("subset\tn\tn_active\tcfd_aupr\tmodel_aupr\n")
            for name, n, active, cfd_score, model_score in rows:
                handle.write(
                    f"{name}\t{n}\t{active}\t{cfd_score:.6f}\t{model_score:.6f}\n"
                )
        print(f"\nwrote {out}")


def cmd_trueot(args) -> None:
    """Train on CHANGE-seq with bulges, test on the refined TrueOT benchmark.

    This is the published protocol: a biochemical assay for training, a
    cellular and individually validated benchmark for testing. Cross-assay
    transfer is the honest test, because in-vitro and in-cell readouts are
    different distributions.
    """
    from .data import guides_in_csv, load_aligned_csv, load_aligned_csvs
    from .evaluate import average_precision, bootstrap_average_precision
    from .features import alignment_feature_names, features_from_alignments

    model = load_cfd_model(args.cfd_weights, args.cfd_pam)
    extended = not args.basic_features
    names = alignment_feature_names(extended=extended)

    # Leakage check first. Six of the ten refined-TrueOT guides also appear in
    # the CHANGE-seq training file, so training on everything and testing on
    # TrueOT scores the model partly on guides it has already seen. Excluding
    # them is the default; --keep-overlap reproduces the leaked number so the
    # size of the effect is visible rather than asserted.
    test_guides = guides_in_csv(args.test)
    train_guides = guides_in_csv(args.train)
    overlap = train_guides & test_guides
    share = len(overlap) / max(1, len(test_guides))
    print(
        f"guides: {len(train_guides)} train, {len(test_guides)} test, "
        f"{len(overlap)} shared ({share:.0%} of test)"
    )
    # Exclude every benchmark guide from every training source, not just the
    # ones that happen to overlap one file.
    excluded = set() if args.keep_overlap else test_guides
    print(
        "  KEEPING overlap, so this result is leaked"
        if args.keep_overlap
        else "  excluding shared guides from training"
    )

    print(f"\nloading training set (keeping {args.negative_rate:.0%} of negatives)")
    train_stats: dict = {}
    train_records, y_train, train_bulges, train_guide_ids, skipped = load_aligned_csvs(
        [args.train],
        "reads",
        threshold=args.threshold,
        negative_rate=args.negative_rate,
        seed=args.seed,
        exclude_guides=excluded or None,
        dedupe=False,
        stats=train_stats,
    )
    print(
        f"  {len(train_records):,} rows, {int(y_train.sum()):,} active, "
        f"{int((train_bulges > 0).sum()):,} with bulges, {skipped:,} skipped"
    )

    print("loading refined TrueOT (no subsampling)")
    test_records, y_test, test_bulges, _, skipped_test = load_aligned_csv(
        args.test, "label", threshold=None
    )
    print(
        f"  {len(test_records):,} rows, {int(y_test.sum()):,} active, "
        f"{int((test_bulges > 0).sum()):,} with bulges, {skipped_test:,} skipped"
    )

    print(f"\nfeaturising with {len(names)} features")
    x_train = features_from_alignments(train_records, model, extended=extended)
    x_test = features_from_alignments(test_records, model, extended=extended)
    cfd_test = x_test[:, names.index("cfd")].astype(np.float64)

    print(f"training stage one ({args.objective})")
    regressor, score = _make_stage(args.objective, args.max_iter, 50, args.seed)
    regressor.fit(x_train, y_train.astype(np.float64))
    predictions = score(regressor, x_test)

    if args.finetune:
        # Two-stage transfer. Stage one learns from a biochemical assay, which
        # is plentiful; stage two learns from a cellular assay, which is what
        # the benchmark measures, using the stage-one score as a feature. The
        # distribution shift between in-vitro and in-cell readouts is the
        # single largest gap between this pipeline and the published state of
        # the art, and training on one assay alone cannot close it.
        names_shown = ", ".join(Path(f).name for f in args.finetune)
        # Stage two gets its own negative rate. One shared rate confounds the
        # two stages: raising it to ask whether stage two wants more negatives
        # also quadruples stage one's training set.
        ft_rate = (
            args.negative_rate
            if args.finetune_negative_rate is None
            else args.finetune_negative_rate
        )
        print(f"\nfine-tuning on cellular data: {names_shown}")
        print(f"  keeping {ft_rate:.0%} of cellular negatives")
        ft_stats: dict = {}
        ft_records, y_ft, ft_bulges, ft_guide_ids, ft_skipped = load_aligned_csvs(
            args.finetune,
            "reads",
            threshold=args.finetune_threshold,
            negative_rate=ft_rate,
            seed=args.seed,
            exclude_guides=excluded or None,
            dedupe=True,
            stats=ft_stats,
        )
        print(
            f"  {len(ft_records):,} rows, {int(y_ft.sum()):,} active "
            f"(reads>{args.finetune_threshold:g}), "
            f"{int((ft_bulges > 0).sum()):,} with bulges, {ft_skipped:,} skipped"
        )
        print(
            f"  {ft_stats['guides']} distinct guides, "
            f"{ft_stats['duplicates']:,} duplicate sites dropped, "
            f"{ft_stats['upgraded']:,} labels raised by a second study"
        )
        x_ft = features_from_alignments(ft_records, model, extended=extended)
        stage_one_on_ft = score(regressor, x_ft)
        if args.crossfit:
            stage_one_on_ft = _crossfit_stage_one(
                x_train,
                y_train,
                np.asarray(train_stats["guide_names"])[train_guide_ids],
                x_ft,
                np.asarray(ft_stats["guide_names"])[ft_guide_ids],
                stage_one_on_ft,
                args.crossfit,
                args.objective,
                args.max_iter,
                args.seed,
            )
        x_ft_stacked = np.hstack(
            [x_ft, stage_one_on_ft[:, None].astype(np.float32)]
        )
        x_test_stacked = np.hstack(
            [x_test, predictions[:, None].astype(np.float32)]
        )
        stage_two, score_two = _make_stage(
            args.objective, args.max_iter, 20, args.seed
        )
        stage_two.fit(x_ft_stacked, y_ft.astype(np.float64))
        predictions = score_two(stage_two, x_test_stacked)

    rows = _score_table(
        y_test, predictions, cfd_test, test_bulges, args.bootstrap, args.seed
    )

    # Keep the predictions so this benchmark can be re-analysed without
    # retraining: a question about the metric should not cost a training run.
    # Named after the result table rather than fixed, because every variant
    # used to write one file and overwrite the last one. Two variants scored on
    # the same test set can be compared by a paired bootstrap, which is far
    # more sensitive than asking whether their separate intervals overlap, and
    # that comparison needs both prediction vectors to still exist.
    predictions_path = Path(args.out).with_suffix(".predictions.npz")
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        predictions_path,
        labels=y_test,
        predictions=predictions,
        cfd=cfd_test,
        bulges=test_bulges,
    )
    print(f"\nsaved predictions to {predictions_path}")

    print(
        "\npublished reference on this benchmark (Yaish & Orenstein 2024):\n"
        "  all sites   their model 0.535, prior tools <=0.237\n"
        "  bulge only  their model >=0.213, prior tools <=0.045"
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as handle:
        handle.write("subset\tn\tn_active\tcfd_aupr\tmodel_aupr\n")
        for name, n, active, cfd_score, model_score in rows:
            handle.write(f"{name}\t{n}\t{active}\t{cfd_score:.6f}\t{model_score:.6f}\n")
    print(f"\nwrote {out}")


def cmd_compare(args) -> None:
    """Paired bootstrap between two saved prediction vectors.

    Two models scored on the same 351,483 sites, each with its own bootstrap
    interval spanning roughly 0.18, will almost always produce overlapping
    intervals. That overlap is not evidence of a tie. Resampling the sites once
    and rescoring both models on that resample cancels the shared noise, and
    the interval on the difference answers the question the overlapping
    intervals cannot.
    """
    from .evaluate import average_precision, bootstrap_paired_difference

    baseline = np.load(args.baseline)
    candidate = np.load(args.candidate)

    if not np.array_equal(baseline["labels"], candidate["labels"]):
        raise SystemExit(
            "these runs were scored on different test rows, so a paired "
            "comparison would be meaningless"
        )
    labels = baseline["labels"]
    bulges = baseline["bulges"]
    a = baseline["predictions"].astype(np.float64)
    b = candidate["predictions"].astype(np.float64)

    print(f"baseline:  {Path(args.baseline).name}")
    print(f"candidate: {Path(args.candidate).name}")
    print(f"{len(labels):,} sites, {int(labels.sum()):,} active")
    print(f"{100 * (1 - args.alpha):.4g}% intervals, {args.bootstrap:,} resamples\n")

    subsets = {
        "all": np.ones(labels.size, dtype=bool),
        "bulge only": bulges > 0,
        "mismatch only": bulges == 0,
    }
    print(
        f"{'subset':>14}  {'active':>7}  {'baseline':>9}  {'candidate':>9}  "
        f"{'paired difference':>26}  {'wins':>6}"
    )
    rows = []
    for name, mask in subsets.items():
        if labels[mask].sum() == 0:
            continue
        first = average_precision(labels[mask], a[mask])
        second = average_precision(labels[mask], b[mask])
        diff, low, high, wins = bootstrap_paired_difference(
            labels[mask],
            a[mask],
            b[mask],
            n_boot=args.bootstrap,
            seed=args.seed,
            alpha=args.alpha,
        )
        # Both tails. Testing only the positive one reports an established
        # harm as undecided, which is the direction of error that flatters
        # whatever is being proposed.
        if low > 0:
            verdict = "better, clears zero"
        elif high < 0:
            verdict = "WORSE, clears zero"
        else:
            verdict = "contains zero"
        print(
            f"{name:>14}  {int(labels[mask].sum()):7d}  {first:9.4f}  "
            f"{second:9.4f}  {diff:+.4f} [{low:+.4f},{high:+.4f}]  {wins:6.1%}"
            f"  {verdict}"
        )
        rows.append((name, int(labels[mask].sum()), first, second, diff, low, high, wins))

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as handle:
            handle.write(
                "subset\tn_active\tbaseline_aupr\tcandidate_aupr\t"
                "difference\tlow\thigh\twin_fraction\n"
            )
            for row in rows:
                handle.write(
                    f"{row[0]}\t{row[1]}\t{row[2]:.6f}\t{row[3]:.6f}\t"
                    f"{row[4]:.6f}\t{row[5]:.6f}\t{row[6]:.6f}\t{row[7]:.4f}\n"
                )
        print(f"\nwrote {out}")


def cmd_select(args) -> None:
    """Choose a configuration without touching the benchmark.

    The benchmark has 100 positives and this project has already read it eight
    times. Correcting for that bounds the damage but cannot undo it, because
    each look shaped the next thing tried. The fix is not a better correction,
    it is to stop selecting on the test set.

    So selection happens here instead, on a guide-level split of the cellular
    data. Stage one trains on the biochemical assay as usual. The cellular
    guides are split in two, stage two trains on one part and is scored on the
    other, and refined TrueOT is never opened. Whatever wins can then be run
    against the benchmark once, and one test needs no multiplicity correction.

    The split is by guide, not by row. Splitting rows would put the same
    guide's sites on both sides, and since off-target activity is strongly
    guide-specific that would score memorisation rather than generalisation.
    """
    from .data import guides_in_csv, load_aligned_csvs
    from .evaluate import bootstrap_average_precision, guide_folds
    from .features import alignment_feature_names, features_from_alignments

    model = load_cfd_model(args.cfd_weights, args.cfd_pam)
    extended = not args.basic_features
    names = alignment_feature_names(extended=extended)

    # Benchmark guides stay excluded even here, so that whatever is selected
    # can be taken to the benchmark afterwards without re-opening the leakage
    # question.
    excluded = guides_in_csv(args.test)
    print(f"excluding {len(excluded)} benchmark guides from both stages")

    print("loading cellular data")
    ft_stats: dict = {}
    ft_records, y_ft, ft_bulges, ft_guide_ids, _ = load_aligned_csvs(
        args.finetune,
        "reads",
        threshold=args.finetune_threshold,
        negative_rate=args.negative_rate,
        seed=args.seed,
        exclude_guides=excluded,
        dedupe=True,
        stats=ft_stats,
    )
    n_guides = ft_stats["guides"]
    print(f"  {len(ft_records):,} rows, {int(y_ft.sum()):,} active, {n_guides} guides")

    # One fold of guides becomes the validation set.
    # The same three-way split the sequence model uses, so the two pipelines
    # can be compared on a fold neither took a decision on. Fold 0 selects the
    # configuration, fold 1 is touched by nothing, the remainder trains.
    # Without this the trees would train on fold 1, and a comparison there
    # would hand them a fold they had already seen.
    # Split seed is separate from the model seed; see cmd_deep for why.
    folds = guide_folds(n_guides, args.splits, seed=args.split_seed)
    held, clean = folds[0], folds[1]
    val_mask = np.isin(ft_guide_ids, held)
    clean_mask = np.isin(ft_guide_ids, clean)
    fit_mask = ~(val_mask | clean_mask)
    print(
        f"\nvalidation split: {len(held)} of {n_guides} guides held out, "
        f"{int(val_mask.sum()):,} rows with {int(y_ft[val_mask].sum()):,} active; "
        f"{int(fit_mask.sum()):,} rows for stage two"
    )
    print(
        f"clean fold, no decisions taken on it: {len(clean)} guides, "
        f"{int(clean_mask.sum()):,} rows with {int(y_ft[clean_mask].sum()):,} active"
    )
    if y_ft[val_mask].sum() == 0:
        raise SystemExit("validation split has no active sites; raise --splits")

    # The validation guides must be held out of stage one as well, and getting
    # this wrong reversed the ranking. All 72 cellular guides also appear in
    # CHANGE-seq, so with stage one trained on them the no-cross-fit
    # configuration scores validation rows with an in-sample feature. That is
    # an advantage it cannot have on the benchmark, whose guides are excluded
    # from stage one entirely, and it made the worst configuration on the
    # benchmark look like the best on validation by 0.03. Validation has to
    # reproduce the test set's conditions or it selects for the wrong thing.
    held_guides = {ft_stats["guide_names"][i] for i in held}
    clean_guides = {ft_stats["guide_names"][i] for i in clean}
    stage_one_excluded = set(excluded) | held_guides | clean_guides
    print(
        f"\nloading biochemical training set ({args.negative_rate:.0%} of "
        f"negatives), excluding {len(stage_one_excluded)} guides: "
        f"{len(excluded)} benchmark, {len(held_guides)} selection, "
        f"{len(clean_guides)} clean"
    )
    train_stats: dict = {}
    train_records, y_train, _, train_guide_ids, _ = load_aligned_csvs(
        [args.train],
        "reads",
        threshold=args.threshold,
        negative_rate=args.negative_rate,
        seed=args.seed,
        exclude_guides=stage_one_excluded,
        dedupe=False,
        stats=train_stats,
    )
    print(f"  {len(train_records):,} rows, {int(y_train.sum()):,} active")

    print("featurising")
    x_train = features_from_alignments(train_records, model, extended=extended)
    x_ft = features_from_alignments(ft_records, model, extended=extended)
    train_guides = np.asarray(train_stats["guide_names"])[train_guide_ids]
    ft_guides = np.asarray(ft_stats["guide_names"])[ft_guide_ids]

    configs = []
    for objective in args.objectives:
        for folds_k in args.crossfit_values:
            configs.append((objective, folds_k))

    rows: list[tuple] = []
    print()
    print(f"{'objective':>10}  {'crossfit':>8}  {'validation AUPR':>24}")
    for objective, folds_k in configs:
        stage_one, score = _make_stage(objective, args.max_iter, 50, args.seed)
        stage_one.fit(x_train, y_train.astype(np.float64))

        stage_one_on_ft = score(stage_one, x_ft)
        if folds_k:
            stage_one_on_ft = _crossfit_stage_one(
                x_train,
                y_train,
                train_guides,
                x_ft,
                ft_guides,
                stage_one_on_ft,
                folds_k,
                objective,
                args.max_iter,
                args.seed,
            )
        stacked = np.hstack([x_ft, stage_one_on_ft[:, None].astype(np.float32)])

        stage_two, score_two = _make_stage(objective, args.max_iter, 20, args.seed)
        stage_two.fit(stacked[fit_mask], y_ft[fit_mask].astype(np.float64))
        predictions = score_two(stage_two, stacked[val_mask])

        point, low, high = bootstrap_average_precision(
            y_ft[val_mask], predictions, n_boot=args.bootstrap, seed=args.seed
        )
        rows.append((objective, folds_k, point, low, high))
        # Kept so configurations can be combined and compared on this split,
        # which carries 834 positives against the benchmark's 100. A claim
        # that cannot be settled on 100 positives read nine times may still
        # be settled here, and nothing here has been used for a benchmark
        # claim.
        if args.save_predictions:
            out_dir = Path(args.save_predictions)
            out_dir.mkdir(parents=True, exist_ok=True)
            for tag, mask, scored in (
                ("stop", val_mask, predictions),
                ("clean", clean_mask, score_two(stage_two, stacked[clean_mask])),
            ):
                np.savez_compressed(
                    out_dir / f"{tag}_trees_{objective}_crossfit{folds_k}.npz",
                    labels=y_ft[mask],
                    predictions=scored,
                    bulges=ft_bulges[mask],
                    guide_ids=ft_guide_ids[mask],
                    row_keys=ft_stats["row_keys"][mask],
                )
        print(
            f"{objective:>10}  {folds_k:>8}  {point:7.4f} [{low:.4f},{high:.4f}]"
        )

    best = max(rows, key=lambda r: r[2])
    print(
        f"\nselected on held-out cellular guides: objective={best[0]}, "
        f"crossfit={best[1]}, validation AUPR {best[2]:.4f}"
    )
    print(
        "run this configuration against the benchmark once. Reading the "
        "benchmark for any configuration not selected here puts the "
        "multiplicity problem back."
    )

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as handle:
            handle.write("objective\tcrossfit\tval_aupr\tlow\thigh\tselected\n")
            for objective, folds_k, point, low, high in rows:
                flag = int((objective, folds_k) == (best[0], best[1]))
                handle.write(
                    f"{objective}\t{folds_k}\t{point:.6f}\t{low:.6f}\t"
                    f"{high:.6f}\t{flag}\n"
                )
        print(f"\nwrote {out}")


def cmd_deep(args) -> None:
    """Train the sequence model, selecting on cellular guides, testing once.

    Two stages, as with the trees: the biochemical assay is plentiful, the
    cellular one is what the benchmark measures. Here the transfer is done by
    continuing training at a lower learning rate rather than by stacking a
    score, which removes the stage-one leakage that cost the tree pipeline a
    cycle to find.

    The epoch is chosen on held-out cellular guides, never on the benchmark.
    The benchmark is read once, at the end, and its guides are excluded from
    both training sources throughout.
    """
    from .data import guides_in_csv
    from .deep import (
        N_CHANNELS,
        batch_positive_probability,
        build_model,
        load_pairs,
        domain_weights,
        load_crisprnet,
        load_pairs_cached,
        pick_device,
        predict,
        predict_joint,
        train,
        train_graded,
        train_joint,
        train_ranking,
    )
    from .evaluate import average_precision, bootstrap_average_precision, guide_folds

    device = pick_device(args.device)
    print(f"device: {device}")

    # Fail before stage one rather than after it. Only the 'rank' stage-two
    # branch concatenates the CrisprNet rows onto the fit set; under 'graded'
    # and 'bce' they were loaded and silently dropped, and the printed
    # "987 cellular + 5,149 CrisprNet" line made the run look like it had
    # trained on them. CrisprNet labels are binary, so routing it into 'graded'
    # needs a gain rule for rows that have a label and no read count, which is
    # a modelling decision and not a plumbing one.
    if args.crisprnet and args.loss != "rank":
        raise SystemExit(
            "--crisprnet only reaches stage two under --loss rank; "
            f"got --loss {args.loss}. Re-run with --loss rank, or drop "
            "--crisprnet to train on the cellular fit fold alone."
        )

    excluded = guides_in_csv(args.test)
    print(f"excluding {len(excluded)} benchmark guides from both training sources")

    cache_dir = Path(args.cache_dir) if args.cache_dir else None

    print("loading cellular pairs")
    cell_stats: dict = {}
    cell_g, cell_t, cell_y, cell_ids, cell_guides, cell_skipped = load_pairs_cached(
        cache_dir / "pairs_cellular.npz" if cache_dir else None,
        args.finetune,
        "reads",
        threshold=args.finetune_threshold,
        negative_rate=args.finetune_negative_rate,
        seed=args.seed,
        exclude_guides=excluded,
        dedupe=True,
        stats=cell_stats,
    )
    print(
        f"  {cell_g.shape[0]:,} rows, {int(cell_y.sum()):,} active, "
        f"{len(cell_guides)} guides, {cell_skipped:,} skipped"
    )

    # Three-way split, not two. Early stopping picks the best of several
    # checkpoints BY scoring the validation set, so that set's score is a
    # maximum over looks and is biased upward. Reporting it as a clean
    # estimate is the same selection error as reading the benchmark nine
    # times. Fold 0 stops training, fold 1 is never used for any decision
    # and is the only honest number, and the rest trains.
    # The fold assignment must NOT depend on the training seed. Sharing one
    # knob means varying the seed also moves the held-out guides, so three
    # "seeds" are three different folds and their spread mixes fold difficulty
    # with initialisation variance. That confound produced a retraction here
    # that was itself wrong.
    folds = guide_folds(len(cell_guides), args.splits, seed=args.split_seed)
    stop_guides, clean_guides = folds[0], folds[1]
    val = np.isin(cell_ids, stop_guides)
    clean = np.isin(cell_ids, clean_guides)
    fit = ~(val | clean)
    print(
        f"  early-stop fold: {len(stop_guides)} guides, {int(val.sum()):,} rows "
        f"with {int(cell_y[val].sum()):,} active"
    )
    print(
        f"  clean fold (no decisions taken on it): {len(clean_guides)} guides, "
        f"{int(clean.sum()):,} rows with {int(cell_y[clean].sum()):,} active"
    )
    if cell_y[val].sum() == 0 or cell_y[clean].sum() == 0:
        raise SystemExit("a split has no active sites; raise --splits")
    validation = (cell_g[val], cell_t[val], cell_y[val])
    # Which guide each early-stop row came from. Supplied to the trainers only
    # under --select-macro, where the restored checkpoint is chosen by the mean
    # of per-guide average precision instead of the pooled value. Left at None
    # otherwise so every number already in this repo reproduces.
    val_guide_ids = cell_ids[val] if args.select_macro else None
    if args.select_macro:
        print(
            f"  selecting checkpoints on per-guide macro AP over "
            f"{len(set(cell_ids[val].tolist()))} early-stop guides"
        )

    # Stage one is loaded ONLY NOW, after the folds are known, so the held-out
    # guides can be excluded from it. Loading it earlier made that structurally
    # impossible, and the consequence was not hypothetical: the CNN's stage one
    # trained on CHANGE-seq rows for the very guides it was then evaluated on,
    # while cmd_select excluded them, so a CNN-versus-trees comparison measured
    # the asymmetry as well as the models. Benchmark guides alone are not
    # enough; 78 of the 114 cellular guides also appear in CHANGE-seq.
    held_names = {cell_guides[i] for i in stop_guides} | {
        cell_guides[i] for i in clean_guides
    }
    stage_one_excluded = set(excluded) | held_names
    print(
        f"\nloading biochemical pairs ({args.negative_rate:.0%} of negatives), "
        f"excluding {len(stage_one_excluded)} guides: {len(excluded)} benchmark "
        f"plus {len(held_names)} held-out cellular"
    )
    bio_g, bio_t, bio_y, _, bio_guides, bio_skipped = load_pairs_cached(
        cache_dir / "pairs_biochemical.npz" if cache_dir else None,
        [args.train],
        "reads",
        threshold=args.threshold,
        negative_rate=args.negative_rate,
        seed=args.seed,
        exclude_guides=stage_one_excluded,
        dedupe=False,
    )
    leaked = set(bio_guides) & held_names
    assert not leaked, f"held-out guides leaked into stage one: {leaked}"
    print(
        f"  {bio_g.shape[0]:,} rows, {int(bio_y.sum()):,} active, "
        f"{len(bio_guides)} guides, {bio_skipped:,} skipped"
    )

    if args.joint:
        # Joint training instead of sequential transfer. The cellular stage has
        # 1,633 positives, which sets both the accuracy ceiling and the seed
        # variance; the biochemical assay has 67,805 and sequential transfer
        # discards them after stage one. Batches stay within one assay because
        # the pairwise loss would otherwise rank a biochemical positive against
        # a cellular negative, which compares two different definitions of
        # active.
        print("\njoint training across both assays, ranking pairs within assay")
        model = build_model(
            channels=N_CHANNELS + 1, width=args.width, dropout=args.dropout
        )
        model, val_score = train_joint(
            model,
            [
                ("biochemical", bio_g, bio_t, bio_y, 0.0),
                ("cellular", cell_g[fit], cell_t[fit], cell_y[fit], 1.0),
            ],
            device,
            steps=args.steps,
            n_pos=args.batch_positives,
            n_neg=args.batch_size - args.batch_positives,
            hard_negatives=args.hard_negatives,
            learning_rate=args.learning_rate,
            seed=args.seed,
            validation=(cell_g[val], cell_t[val], cell_y[val], 1.0),
            validation_guides=val_guide_ids,
            eval_every=args.eval_every,
        )
        print(f"selected on held-out cellular guides: val AUPR {val_score:.4f}")

        def _score(g, t):
            return predict_joint(model, g, t, 1.0, device)

        clean_scores = _score(cell_g[clean], cell_t[clean])
        from .evaluate import average_precision as _ap

        print(
            f"  clean-fold AUPR {_ap(cell_y[clean], clean_scores):.4f} "
            f"(no decision taken on this fold)"
        )
        if args.save_predictions:
            out_dir = Path(args.save_predictions)
            out_dir.mkdir(parents=True, exist_ok=True)
            for tag, mask, scores in (
                ("stop", val, _score(cell_g[val], cell_t[val])),
                ("clean", clean, clean_scores),
            ):
                bulge_mask = (cell_g[mask] == 4).any(axis=1) | (
                    cell_t[mask] == 4
                ).any(axis=1)
                np.savez_compressed(
                    out_dir / f"{tag}_cnn_joint.npz",
                    labels=cell_y[mask],
                    predictions=scores,
                    bulges=bulge_mask.astype(np.int16),
                    guide_ids=cell_ids[mask],
                    row_keys=cell_stats["row_keys"][mask],
                )
            print(f"  wrote stop-fold and clean-fold predictions to {out_dir}")

        print("\nreading the benchmark, once")
        test_stats: dict = {}
        test_g, test_t, test_y, _, _, test_skipped = load_pairs(
            [args.test], "label", threshold=None, dedupe=False, stats=test_stats
        )
        scores = _score(test_g, test_t)
        bulges = (test_g == 4).any(axis=1) | (test_t == 4).any(axis=1)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out.with_suffix(".predictions.npz"),
            labels=test_y, predictions=scores,
            cfd=np.zeros_like(scores), bulges=bulges.astype(np.int16),
            row_keys=test_stats["row_keys"],
        )
        from .evaluate import bootstrap_average_precision as _boot

        print()
        print(f"{'subset':>14}  {'n':>8}  {'active':>7}  {'model AUPR':>24}")
        with open(out, "w") as handle:
            handle.write("subset\tn\tn_active\tmodel_aupr\tlow\thigh\n")
            for name, mask in (("all", np.ones(test_y.size, bool)),
                               ("bulge only", bulges), ("mismatch only", ~bulges)):
                if test_y[mask].sum() == 0:
                    continue
                a, lo, hi = _boot(test_y[mask], scores[mask],
                                  n_boot=args.bootstrap, seed=args.seed)
                print(f"{name:>14}  {int(mask.sum()):>8,}  "
                      f"{int(test_y[mask].sum()):>7}  {a:7.4f} [{lo:.4f},{hi:.4f}]")
                handle.write(f"{name}\t{int(mask.sum())}\t{int(test_y[mask].sum())}"
                             f"\t{a:.6f}\t{lo:.6f}\t{hi:.6f}\n")
        print(f"\nwrote {out}")
        return

    print("\nstage one, biochemical")
    model = build_model(width=args.width, dropout=args.dropout)
    model, _ = train(
        model,
        bio_g,
        bio_t,
        bio_y,
        device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        validation=validation,
        validation_guides=val_guide_ids,
    )

    # Optional third source for stage two. CrisprNet carries 13,987 positives
    # against the 1,633 the cellular fit fold gives, but how many survive
    # depends on the benchmark. Against Refined TrueOT's 10 guides none are
    # excluded. Against the 36-guide held-out set 33 of CrisprNet's 1,087
    # guides overlap, which drops 1,531,836 of its 1,805,433 rows and 8,838 of
    # its 13,987 positives, leaving 5,149. Its guides also recur in the
    # cellular assays, so the held-out stop and clean folds must be excluded as
    # well: otherwise a guide reserved for evaluation re-enters training
    # through the side door and the clean fold stops being clean.
    #
    # Only the 'rank' branch below reads extra_g/extra_t/extra_y. The guard at
    # the top of this function refuses the other losses rather than loading the
    # file, printing a combined positive count and then discarding it, which is
    # what it used to do: a five-config sweep read as a success while two of its
    # configs were bit-for-bit the baseline.
    extra_g = extra_t = extra_y = extra_ids = None
    fit_mask_for_weights = fit
    if args.crisprnet:
        held_names = {cell_guides[i] for i in stop_guides} | {
            cell_guides[i] for i in clean_guides
        }
        print(
            f"\nloading CrisprNet, excluding {len(excluded)} benchmark guides "
            f"and {len(held_names)} held-out cellular guides"
        )
        extra_g, extra_t, extra_y, extra_ids, extra_names, _ = load_crisprnet(
            args.crisprnet,
            negative_rate=args.finetune_negative_rate,
            seed=args.seed,
            exclude_guides=set(excluded) | held_names,
        )
        leaked = set(extra_names) & held_names
        assert not leaked, f"held-out guides leaked into CrisprNet: {leaked}"
        print(
            f"  stage two positives: {int(cell_y[fit].sum()):,} cellular "
            f"+ {int(extra_y.sum()):,} CrisprNet "
            f"= {int(cell_y[fit].sum()) + int(extra_y.sum()):,}"
        )

    # Stage one keeps BCE because its imbalance is 1:21, so a batch of 1024
    # contains a positive essentially always. Stage two is 1:2278, where the
    # same batch contains one only 36% of the time, so two thirds of its
    # steps would carry no positive signal at all.
    fit_rate = batch_positive_probability(
        int(fit.sum()), int(cell_y[fit].sum()), args.batch_size
    )
    print(
        f"\nstage two, cellular. A uniform batch of {args.batch_size} would "
        f"contain a positive {fit_rate:.1%} of the time."
    )
    if args.loss == "graded":
        # Graded read counts instead of thresholded labels. The only remaining
        # direction the common-support result does not rule out, because it
        # extracts more from on-distribution data rather than importing
        # off-distribution data.
        model, val_score = train_graded(
            model,
            cell_g[fit],
            cell_t[fit],
            cell_y[fit],
            cell_stats["values"][fit],
            device,
            steps=args.steps,
            n_pos=args.batch_positives,
            n_neg=args.batch_size - args.batch_positives,
            hard_negatives=args.hard_negatives,
            learning_rate=args.learning_rate * args.finetune_lr_scale,
            seed=args.seed,
            validation=validation,
        validation_guides=val_guide_ids,
            eval_every=args.eval_every,
        )
    elif args.loss == "rank":
        fit_g, fit_t, fit_y = cell_g[fit], cell_t[fit], cell_y[fit]
        sample_weights = None
        if extra_g is not None:
            n_target = fit_g.shape[0]
            fit_g = np.concatenate([fit_g, extra_g])
            fit_t = np.concatenate([fit_t, extra_t])
            fit_y = np.concatenate([fit_y, extra_y])
            print(f"  stage two trains on {fit_g.shape[0]:,} pooled rows")
            if args.domain_weight:
                # Reweight rather than discard. Adding these at full strength
                # measured -0.20 on the benchmark; under covariate shift the
                # correct weight is the density ratio, which a domain
                # discriminator estimates.
                print("\nestimating importance weights by domain discriminator")
                per_guide = domain_weights(
                    cell_g[fit_mask_for_weights],
                    cell_t[fit_mask_for_weights],
                    extra_g,
                    extra_t,
                    extra_ids,
                    device,
                    steps=args.domain_steps,
                    seed=args.seed,
                )
                sample_weights = np.concatenate(
                    [np.ones(n_target), per_guide[extra_ids]]
                )
                print(
                    f"  target rows weight 1.0; source rows "
                    f"{sample_weights[n_target:].min():.3f} to "
                    f"{sample_weights[n_target:].max():.3f}"
                )
        model, val_score = train_ranking(
            model,
            fit_g,
            fit_t,
            fit_y,
            device,
            steps=args.steps,
            n_pos=args.batch_positives,
            n_neg=args.batch_size - args.batch_positives,
            hard_negatives=args.hard_negatives,
            learning_rate=args.learning_rate * args.finetune_lr_scale,
            seed=args.seed,
            validation=validation,
        validation_guides=val_guide_ids,
            eval_every=args.eval_every,
            weights=sample_weights,
        )
    else:
        model, val_score = train(
            model,
            cell_g[fit],
            cell_t[fit],
            cell_y[fit],
            device,
            epochs=args.finetune_epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate * args.finetune_lr_scale,
            seed=args.seed,
            validation=validation,
        validation_guides=val_guide_ids,
        )
    print(f"selected on held-out cellular guides: val AUPR {val_score:.4f}")

    from .evaluate import average_precision as _ap

    clean_scores = predict(model, cell_g[clean], cell_t[clean], device)
    print(
        f"  clean-fold AUPR {_ap(cell_y[clean], clean_scores):.4f} "
        f"(no decision was taken on this fold; the early-stop fold's "
        f"{val_score:.4f} is a maximum over checkpoints)"
    )

    if args.save_predictions:
        out_dir = Path(args.save_predictions)
        out_dir.mkdir(parents=True, exist_ok=True)
        for tag, mask, scores in (
            ("stop", val, predict(model, cell_g[val], cell_t[val], device)),
            ("clean", clean, clean_scores),
        ):
            bulge_mask = (cell_g[mask] == 4).any(axis=1) | (
                cell_t[mask] == 4
            ).any(axis=1)
            np.savez_compressed(
                out_dir / f"{tag}_cnn_{args.loss}.npz",
                labels=cell_y[mask],
                predictions=scores,
                bulges=bulge_mask.astype(np.int16),
                guide_ids=cell_ids[mask],
                row_keys=cell_stats["row_keys"][mask],
            )
        print(f"  wrote stop-fold and clean-fold predictions to {out_dir}")

    print("\nreading the benchmark, once")
    test_g, test_t, test_y, _, _, test_skipped = load_pairs(
        [args.test], "label", threshold=None, dedupe=False
    )
    print(
        f"  {test_g.shape[0]:,} rows, {int(test_y.sum()):,} active, "
        f"{test_skipped:,} skipped"
    )
    scores = predict(model, test_g, test_t, device)

    bulges = (test_g == 4).any(axis=1) | (test_t == 4).any(axis=1)
    subsets = {
        "all": np.ones(test_y.size, dtype=bool),
        "bulge only": bulges,
        "mismatch only": ~bulges,
    }
    rows: list[tuple] = []
    print()
    print(f"{'subset':>14}  {'n':>8}  {'active':>7}  {'model AUPR':>24}")
    for name, mask in subsets.items():
        if test_y[mask].sum() == 0:
            continue
        point, low, high = bootstrap_average_precision(
            test_y[mask], scores[mask], n_boot=args.bootstrap, seed=args.seed
        )
        rows.append((name, int(mask.sum()), int(test_y[mask].sum()), point, low, high))
        print(
            f"{name:>14}  {int(mask.sum()):>8,}  {int(test_y[mask].sum()):>7}  "
            f"{point:7.4f} [{low:.4f},{high:.4f}]"
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out.with_suffix(".predictions.npz"),
        labels=test_y,
        predictions=scores,
        cfd=np.zeros_like(scores),
        bulges=bulges.astype(np.int16),
    )
    with open(out, "w") as handle:
        handle.write("subset\tn\tn_active\tmodel_aupr\tlow\thigh\n")
        for name, n, active, point, low, high in rows:
            handle.write(f"{name}\t{n}\t{active}\t{point:.6f}\t{low:.6f}\t{high:.6f}\n")
    print(f"\nwrote {out} and {out.with_suffix('.predictions.npz')}")


def cmd_pssm(args) -> None:
    """Fit the position-specific substitution model and test once.

    Three training sets are fitted and compared on held-out cellular guides:
    biochemical only, which has 67,805 positives; cellular only, which has the
    1,633 the benchmark resembles; and both pooled. The choice is made on
    validation, so the benchmark is read once for whichever wins.

    There are 864 coefficients. Cellular alone offers under two positives per
    coefficient, which is why the better-powered biochemical fit is a real
    candidate despite the assay shift rather than an obvious loser.
    """
    from .data import guides_in_csv
    from .deep import load_pairs_cached
    from .evaluate import average_precision, bootstrap_average_precision, guide_folds
    from .pssm import design_matrix, fit, score

    excluded = guides_in_csv(args.test)
    print(f"excluding {len(excluded)} benchmark guides from every training source")
    cache_dir = Path(args.cache_dir) if args.cache_dir else None

    print(f"\nloading biochemical pairs (keeping {args.negative_rate:.0%} of negatives)")
    bio_stats: dict = {}
    bio_g, bio_t, bio_y, _, _, _ = load_pairs_cached(
        cache_dir / "pairs_biochemical.npz" if cache_dir else None,
        [args.train], "reads", threshold=args.threshold,
        negative_rate=args.negative_rate, seed=args.seed,
        exclude_guides=excluded, dedupe=False, stats=bio_stats,
    )
    print(f"  {bio_g.shape[0]:,} rows, {int(bio_y.sum()):,} active")

    print("loading cellular pairs")
    cell_stats: dict = {}
    cell_g, cell_t, cell_y, cell_ids, cell_guides, _ = load_pairs_cached(
        cache_dir / "pairs_cellular.npz" if cache_dir else None,
        args.finetune, "reads", threshold=args.finetune_threshold,
        negative_rate=args.finetune_negative_rate, seed=args.seed,
        exclude_guides=excluded, dedupe=True, stats=cell_stats,
    )
    print(f"  {cell_g.shape[0]:,} rows, {int(cell_y.sum()):,} active, {len(cell_guides)} guides")

    held = guide_folds(len(cell_guides), args.splits, seed=args.split_seed)[0]
    val = np.isin(cell_ids, held)
    fit_mask = ~val
    print(
        f"  validation: {len(held)} guides held out, {int(val.sum()):,} rows "
        f"with {int(cell_y[val].sum()):,} active"
    )

    print("\nbuilding sparse design matrices")
    x_bio = design_matrix(bio_g, bio_t)
    x_cell = design_matrix(cell_g, cell_t)
    x_val, y_val = x_cell[val], cell_y[val]

    from scipy import sparse

    candidates = {
        "biochemical": (x_bio, bio_y),
        "cellular": (x_cell[fit_mask], cell_y[fit_mask]),
        "pooled": (
            sparse.vstack([x_bio, x_cell[fit_mask]], format="csr"),
            np.concatenate([bio_y, cell_y[fit_mask]]),
        ),
    }

    rows, fitted = [], {}
    print(f"\n{'training set':>14}  {'rows':>12}  {'active':>8}  {'validation AUPR':>24}")
    for name, (x, y) in candidates.items():
        model = fit(x, y, max_iter=args.max_iter, C=args.C, seed=args.seed,
                    log=lambda *a: None)
        point, low, high = bootstrap_average_precision(
            y_val, score(model, x_val), n_boot=args.bootstrap, seed=args.seed
        )
        rows.append((name, x.shape[0], int(y.sum()), point, low, high))
        fitted[name] = model
        print(f"{name:>14}  {x.shape[0]:12,}  {int(y.sum()):8,}  "
              f"{point:7.4f} [{low:.4f},{high:.4f}]")

    best = max(rows, key=lambda r: r[3])
    print(f"\nselected on held-out cellular guides: {best[0]}, val AUPR {best[3]:.4f}")

    if args.save_predictions:
        out_dir = Path(args.save_predictions)
        out_dir.mkdir(parents=True, exist_ok=True)
        val_bulges = (cell_g[val] == 4).any(axis=1) | (cell_t[val] == 4).any(axis=1)
        np.savez_compressed(
            out_dir / "val_pssm.npz",
            labels=y_val, predictions=score(fitted[best[0]], x_val),
            bulges=val_bulges.astype(np.int16), guide_ids=cell_ids[val],
            row_keys=cell_stats["row_keys"][val],
        )
        print(f"  wrote validation predictions to {out_dir}")

    print("\nreading the benchmark, once")
    test_stats: dict = {}
    test_g, test_t, test_y, _, _, _ = load_pairs_cached(
        None, [args.test], "label", threshold=None, dedupe=False, stats=test_stats
    )
    x_test = design_matrix(test_g, test_t)
    predictions = score(fitted[best[0]], x_test)
    bulges = (test_g == 4).any(axis=1) | (test_t == 4).any(axis=1)
    print(f"  {test_g.shape[0]:,} rows, {int(test_y.sum()):,} active")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out.with_suffix(".predictions.npz"),
        labels=test_y, predictions=predictions,
        cfd=np.zeros_like(predictions), bulges=bulges.astype(np.int16),
        row_keys=test_stats["row_keys"],
    )
    print()
    print(f"{'subset':>14}  {'n':>8}  {'active':>7}  {'model AUPR':>24}")
    with open(out, "w") as handle:
        handle.write("subset\tn\tn_active\tmodel_aupr\tlow\thigh\n")
        for name, mask in (("all", np.ones(test_y.size, bool)),
                           ("bulge only", bulges), ("mismatch only", ~bulges)):
            if test_y[mask].sum() == 0:
                continue
            a, lo, hi = bootstrap_average_precision(
                test_y[mask], predictions[mask], n_boot=args.bootstrap, seed=args.seed
            )
            print(f"{name:>14}  {int(mask.sum()):>8,}  {int(test_y[mask].sum()):>7}  "
                  f"{a:7.4f} [{lo:.4f},{hi:.4f}]")
            handle.write(f"{name}\t{int(mask.sum())}\t{int(test_y[mask].sum())}"
                         f"\t{a:.6f}\t{lo:.6f}\t{hi:.6f}\n")
    print(f"\nwrote {out}")


def cmd_bulges(args) -> None:
    """Score the measured bulge sites that standard pipelines cannot reach."""
    from .data import load_bulge_sites
    from .evaluate import evaluate_bulge_sites

    sites, malformed = load_bulge_sites(args.measured)
    model = load_cfd_model(args.cfd_weights, args.cfd_pam)
    by_kind: dict[str, int] = {}
    for site in sites:
        by_kind[site.kind] = by_kind.get(site.kind, 0) + 1

    print(f"{len(sites):,} measured bulge sites ({malformed} malformed rows skipped)")
    for kind, count in sorted(by_kind.items()):
        print(f"  {kind} bulge: {count:,}")
    print(
        "\nThese have no candidate row under mismatch-only enumeration, so every\n"
        "model trained on the standard candidate set scores them not badly but\n"
        "never. There are no paired negatives, so this is rank correlation\n"
        "against measured reads, not AUPR.\n"
    )

    results = evaluate_bulge_sites(sites, model)
    print(f"{'subset':>10}  {'n':>7}  {'CFD rho':>9}  {'mismatch rho':>13}  {'median reads':>13}")
    for name in ("all", "rna", "dna"):
        if name not in results:
            continue
        r = results[name]
        print(
            f"{name:>10}  {int(r['n']):>7,}  {r['cfd_spearman']:9.4f}  "
            f"{r['mismatch_spearman']:13.4f}  {r['median_reads']:13.0f}"
        )


def cmd_validate(args) -> None:
    """Measure how many planted off-targets the enumerator actually recovers.

    A scoring model is worth nothing if the search step silently misses sites,
    and a miss is invisible without ground truth. The demo genome records every
    site it plants, so recall is directly measurable, broken down by mismatch
    count.
    """
    index = _build_index(args)

    planted: list[dict] = []
    with open(args.planted) as fh:
        header = fh.readline().rstrip("\n").split("\t")
        for line in fh:
            if line.strip():
                planted.append(dict(zip(header, line.rstrip("\n").split("\t"))))
    if not planted:
        raise SystemExit(f"no planted sites in {args.planted}")

    by_guide: dict[str, list[dict]] = {}
    for row in planted:
        by_guide.setdefault(row["guide"], []).append(row)

    def label(row: dict) -> str:
        kind = row.get("bulge", "none")
        return f"{row['mismatches']} mismatch" if kind == "none" else f"{kind} bulge"

    def recall(bulge_budget: int) -> tuple[dict[str, list[int]], list[tuple[str, dict]]]:
        counts: dict[str, list[int]] = {}
        missed: list[tuple[str, dict]] = []
        for guide, rows in by_guide.items():
            hits = {
                o.site.start
                for o in index.find_offtargets(
                    guide,
                    max_mismatches=args.max_mismatches,
                    min_cfd=0.0,
                    max_bulges=bulge_budget,
                )
            }
            for row in rows:
                tally = counts.setdefault(label(row), [0, 0])
                tally[1] += 1
                if int(row["site_start"]) in hits:
                    tally[0] += 1
                else:
                    missed.append((guide, row))
        return counts, missed

    print(f"indexed {len(index):,} protospacers")
    print(
        f"{len(planted)} planted sites across {len(by_guide)} guides, "
        f"searching up to {args.max_mismatches} mismatches"
    )

    # Mismatch-only first, then with the bulge budget. The difference is the
    # whole argument for bulge-aware search: the sites a mismatch-only
    # enumerator misses are not ranked low, they are structurally invisible.
    without, _ = recall(0)
    with_bulges, missed = recall(args.max_bulges_search)

    print(f"\n{'site class':>16}  {'mismatch-only':>16}  {'with bulges':>16}")
    for key in sorted(with_bulges, key=lambda k: ("bulge" in k, k)):
        a_found, a_total = without.get(key, [0, 0])
        b_found, b_total = with_bulges[key]
        print(
            f"{key:>16}  {a_found:>5} / {a_total:<4} {a_found / a_total:6.0%}  "
            f"{b_found:>5} / {b_total:<4} {b_found / b_total:6.0%}"
        )

    a_found = sum(v[0] for v in without.values())
    b_found = sum(v[0] for v in with_bulges.values())
    total = len(planted)
    print(
        f"{'overall':>16}  {a_found:>5} / {total:<4} {a_found / total:6.0%}  "
        f"{b_found:>5} / {total:<4} {b_found / total:6.0%}"
    )

    if missed:
        print(f"\n{len(missed)} site(s) still missed with bulges enabled:")
        for guide, row in missed[:10]:
            print(
                f"  {guide}  {row['chrom']}:{row['site_start']}  "
                f"{row['protospacer']}|{row['pam']}  "
                f"{row['mismatches']}mm {row.get('bulge', 'none')}"
            )
        raise SystemExit(
            f"\nenumeration recall is {b_found / total:.1%}, not 100% -- "
            f"the search step is losing sites that were planted"
        )
    print("\nevery planted site was recovered with bulges enabled")


def _report(result, optimum: float | None) -> None:
    gap = "" if optimum is None else f"{result.energy - optimum:+.5f}"
    print(
        f"{result.name:>20}  energy {result.energy:10.5f}  gap {gap:>10}  "
        f"|S|={int(result.x.sum())}  {result.seconds * 1000:8.1f} ms"
    )
    if "expectation" in result.extra:
        print(
            f"{'':>20}  expectation {result.extra['expectation']:10.5f}  "
            f"argmax energy {result.extra['argmax_energy']:10.5f}  "
            f"p(argmax)={result.extra['top_probability']:.4f}  "
            f"feasible mass={result.extra['feasible_mass']:.4f}"
        )


def cmd_solve(args) -> None:
    index = _build_index(args)
    pool = _candidate_pool(args, index)
    if not pool:
        raise SystemExit("no candidates in that window")
    candidates = prefilter(pool, args.n)
    shared = dict(
        w_offtarget=args.w_offtarget,
        w_efficiency=args.w_efficiency,
        w_shared=args.w_shared,
        w_spacing=args.w_spacing,
        min_spacing=args.min_spacing,
    )
    qubo = build_guide_qubo(candidates, k=args.k, **shared)
    # The same problem without the cardinality penalty. The XY mixer enforces
    # "exactly k" through the state space instead, so it needs this version.
    objective = build_guide_qubo(candidates, k=args.k, penalty=0.0, **shared)

    print(f"indexed {len(index):,} protospacers")
    print(f"candidate pool {len(pool)} -> {len(candidates)} after prefilter")
    print(f"QUBO n={qubo.n}  k={args.k}  penalty={qubo.meta['penalty']:.3f}")
    pairs = qubo.n * (qubo.n - 1) // 2
    problem_pairs = int(np.count_nonzero(np.triu(objective.Q, 1)))
    print(
        f"off-diagonal couplings: {problem_pairs} of {pairs} pairs from the "
        f"problem itself (the penalty couples all {pairs})\n"
    )

    exact = brute_force(qubo) if qubo.n <= 22 else None
    optimum = exact.energy if exact else None

    # Say how hard the instance is before reporting who solved it.
    spectrum = feasible_spectrum(objective, args.k)
    greedy_probe = greedy(objective, args.k)
    print(
        f"instance hardness: {spectrum.size} feasible sets, "
        f"optimum {spectrum[0]:.5f}, worst {spectrum[-1]:.5f}, "
        f"greedy ranks {rank_of(greedy_probe.energy, spectrum)}/{spectrum.size}"
    )
    if rank_of(greedy_probe.energy, spectrum) == 1:
        print(
            "  NOTE: greedy is already optimal here, so this instance does not "
            "discriminate between solvers.\n"
        )
    else:
        print()

    results = []
    if exact:
        results.append(exact)
    results.append(greedy(objective, args.k))
    results.append(simulated_annealing(qubo, seed=args.seed))
    results.append(constrained_annealing(objective, args.k, seed=args.seed))

    qx = qaoa(qubo, p=args.p, seed=args.seed, mixer="x", k=args.k)
    results.append(qx)
    # Judge the penalty encoding on what a practitioner would ship: its output
    # repaired to feasibility, not its raw infeasible bitstring.
    repaired = repair_to_cardinality(qx.x, objective, args.k)
    results.append(
        SolverResult(
            "qaoa_x_repaired", repaired, objective.energy(repaired), qx.seconds, {}
        )
    )
    results.append(qaoa(objective, p=args.p, seed=args.seed, mixer="xy", k=args.k))

    for r in results:
        _report(r, optimum)

    # The two encodings must agree on every feasible point, or the energies
    # above are not comparable.
    xy = results[-1]
    if int(xy.x.sum()) == args.k:
        drift = abs(objective.energy(xy.x) - qubo.energy(xy.x))
        print(
            f"\nencoding check: penalised and penalty-free energies agree on the "
            f"xy solution to {drift:.2e}"
        )
    else:
        print(f"\nencoding check: xy solution has weight {int(xy.x.sum())}, expected {args.k}")

    best = exact or min(results, key=lambda r: r.energy)
    print(f"\nselected guide set (from {best.name}):")
    for i in best.support:
        c = candidates[i]
        print(
            f"  {c.spacer}  {c.label}  burden={c.burden:.4f}  "
            f"worst={c.worst_offtarget:.4f}  eff={c.efficiency:.2f}  cut={c.cut}"
        )


def cmd_benchmark(args) -> None:
    index = _build_index(args)
    pool = _candidate_pool(args, index)
    if len(pool) < args.n:
        raise SystemExit(f"pool has {len(pool)} candidates, need at least {args.n}")

    ps = [int(x) for x in args.p_values.split(",")]
    rng = random.Random(args.seed)
    rows: list[tuple] = []

    print(
        f"pool {len(pool)} candidates; {args.instances} instances "
        f"of n={args.n}, k={args.k}"
    )
    print(f"QAOA depths: {ps}\n")

    weights = dict(
        w_offtarget=args.w_offtarget,
        w_efficiency=args.w_efficiency,
        w_shared=args.w_shared,
        w_spacing=args.w_spacing,
        min_spacing=args.min_spacing,
    )

    def row(inst, n, solver, p, result, optimum):
        return (
            inst, n, args.k, solver, p, result.energy, optimum,
            result.energy - optimum,
            int(abs(result.energy - optimum) < 1e-9),
            int(result.x.sum()),
            result.extra.get("feasible_mass", float("nan")),
            result.seconds,
        )

    for inst in range(args.instances):
        candidates = rng.sample(pool, args.n)
        qubo = build_guide_qubo(candidates, k=args.k, **weights)
        objective = build_guide_qubo(candidates, k=args.k, penalty=0.0, **weights)

        exact = brute_force(qubo)
        optimum = exact.energy
        per_instance = [row(inst, qubo.n, "brute_force", 0, exact, optimum)]

        per_instance.append(
            row(inst, qubo.n, "greedy", 0, greedy(objective, args.k), optimum)
        )

        sa = simulated_annealing(qubo, seed=args.seed + inst)
        per_instance.append(row(inst, qubo.n, "penalised_annealing", 0, sa, optimum))

        csa = constrained_annealing(objective, args.k, seed=args.seed + inst)
        per_instance.append(row(inst, qubo.n, "constrained_annealing", 0, csa, optimum))

        for p in ps:
            qx = qaoa(
                qubo, p=p, seed=args.seed + inst,
                restarts=args.qaoa_restarts, mixer="x", k=args.k,
            )
            per_instance.append(row(inst, qubo.n, "qaoa_x", p, qx, optimum))
            fixed = repair_to_cardinality(qx.x, objective, args.k)
            per_instance.append(
                row(
                    inst, qubo.n, "qaoa_x_repaired", p,
                    SolverResult(
                        "qaoa_x_repaired", fixed, objective.energy(fixed),
                        qx.seconds, {},
                    ),
                    optimum,
                )
            )
            qxy = qaoa(
                objective, p=p, seed=args.seed + inst,
                restarts=args.qaoa_restarts, mixer="xy", k=args.k,
            )
            per_instance.append(row(inst, qubo.n, "qaoa_xy", p, qxy, optimum))

        rows.extend(per_instance)
        print(f"instance {inst}: optimum {optimum:.5f}")
        for r in per_instance:
            tag = f"{r[3]}" + (f" p={r[4]}" if r[4] else "")
            print(
                f"    {tag:>24}  energy {r[5]:10.5f}  gap {r[7]:+10.5f}  "
                f"|S|={r[9]:<3d} {r[11] * 1000:9.1f} ms"
            )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        fh.write("\t".join(BENCHMARK_COLUMNS) + "\n")
        for r in rows:
            fh.write("\t".join(str(v) for v in r) + "\n")

    print(f"\nwrote {out}")
    print("\nhit rate (instances reaching the exact optimum) and mean runtime:")
    combos: list[tuple[str, int]] = []
    for r in rows:
        if (r[3], r[4]) not in combos:
            combos.append((r[3], r[4]))
    for name, p in combos:
        sel = [r for r in rows if r[3] == name and r[4] == p]
        hits = sum(r[8] for r in sel)
        feasible = sum(1 for r in sel if r[9] == args.k)
        mean_ms = sum(r[11] for r in sel) / max(1, len(sel)) * 1000
        mean_gap = sum(r[7] for r in sel) / max(1, len(sel))
        label = name + (f" p={p}" if p else "")
        print(
            f"  {label:>24}  optimum {hits}/{len(sel)}  feasible {feasible}/{len(sel)}"
            f"  mean gap {mean_gap:+9.5f}  mean {mean_ms:9.1f} ms"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="qcrispr", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_genome_args(p):
        p.add_argument("--genome", default=str(DEFAULT_GENOME))
        p.add_argument("--chrom", default="demo_chr")
        p.add_argument("--start", type=int, default=50_000)
        p.add_argument("--end", type=int, default=50_300)
        p.add_argument("--max-mismatches", dest="max_mismatches", type=int, default=4)
        p.add_argument(
            "--max-bulges",
            dest="max_bulges_search",
            type=int,
            default=1,
            help="bulge budget for off-target search (0 disables bulge alignment)",
        )
        p.add_argument(
            "--locus-window",
            dest="locus_window",
            type=int,
            default=30,
            help="cut sites within this many bp count as one off-target locus",
        )
        p.add_argument(
            "--cfd-weights",
            dest="cfd_weights",
            default=str(DEFAULT_CFD_MISMATCH),
            help="TSV of CFD mismatch weights (scripts/import_cfd.py writes it)",
        )
        p.add_argument(
            "--cfd-pam",
            dest="cfd_pam",
            default=str(DEFAULT_CFD_PAM),
            help="TSV of CFD PAM factors (scripts/import_cfd.py writes it)",
        )
        p.add_argument(
            "--parameterised",
            dest="parameterised",
            action="store_true",
            help="force the built-in approximation instead of the published tables",
        )

    def add_weight_args(p):
        p.add_argument("--w-offtarget", dest="w_offtarget", type=float, default=1.0)
        p.add_argument("--w-efficiency", dest="w_efficiency", type=float, default=1.0)
        p.add_argument("--w-shared", dest="w_shared", type=float, default=1.0)
        p.add_argument("--w-spacing", dest="w_spacing", type=float, default=1.0)
        p.add_argument("--min-spacing", dest="min_spacing", type=int, default=50)

    g = sub.add_parser("demo-genome", help="write a deterministic synthetic genome")
    g.add_argument("--out", default=str(DEFAULT_GENOME))
    g.add_argument("--planted", default=str(DEFAULT_PLANTED))
    g.add_argument("--length", type=int, default=120_000)
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--target-start", dest="target_start", type=int, default=50_000)
    g.add_argument("--target-len", dest="target_len", type=int, default=300)
    g.set_defaults(func=cmd_demo_genome)

    c = sub.add_parser("candidates", help="list guides and their off-target burden")
    add_genome_args(c)
    c.add_argument("--top", type=int, default=20)
    c.set_defaults(func=cmd_candidates)

    d = sub.add_parser("dataset", help="build the measured CHANGE-seq dataset")
    d.add_argument(
        "--candidates",
        default=str(ROOT / "external" / "syseval" / "output_file_pam_change.txt"),
    )
    d.add_argument(
        "--measured", default=str(ROOT / "external" / "syseval" / "changeseq.xlsx")
    )
    d.add_argument("--out", default=str(ROOT / "data" / "changeseq.npz"))
    d.add_argument("--threshold", type=float, default=100.0)
    d.set_defaults(func=cmd_dataset)

    e = sub.add_parser("evaluate", help="cross-validate against published CFD")
    e.add_argument("--dataset", default=str(ROOT / "data" / "changeseq.npz"))
    e.add_argument("--cfd-weights", dest="cfd_weights", default=str(DEFAULT_CFD_MISMATCH))
    e.add_argument("--cfd-pam", dest="cfd_pam", default=str(DEFAULT_CFD_PAM))
    e.add_argument("--folds", type=int, default=10)
    e.add_argument("--threshold", type=float, default=100.0)
    e.add_argument("--max-iter", dest="max_iter", type=int, default=200)
    e.add_argument(
        "--basic-features",
        dest="basic_features",
        action="store_true",
        help="drop the per-position mismatch-identity columns",
    )
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--out", default=str(ROOT / "results" / "offtarget_eval.tsv"))
    e.set_defaults(func=cmd_evaluate)

    t = sub.add_parser("trueot", help="train on CHANGE-seq, test on refined TrueOT")
    t.add_argument(
        "--train",
        default=str(
            ROOT / "external" / "crispr_bulge" / "datasets" / "CHANGEseq"
            / "include_on_targets" / "CHANGEseq_CR_Lazzarotto_2020_dataset.csv"
        ),
    )
    t.add_argument(
        "--test",
        default=str(
            ROOT / "external" / "crispr_bulge" / "datasets" / "Refined_TrueOT.csv"
        ),
    )
    t.add_argument("--cfd-weights", dest="cfd_weights", default=str(DEFAULT_CFD_MISMATCH))
    t.add_argument("--cfd-pam", dest="cfd_pam", default=str(DEFAULT_CFD_PAM))
    t.add_argument("--threshold", type=float, default=100.0)
    t.add_argument("--negative-rate", dest="negative_rate", type=float, default=0.3)
    t.add_argument("--max-iter", dest="max_iter", type=int, default=300)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--basic-features", dest="basic_features", action="store_true")
    t.add_argument(
        "--keep-overlap",
        dest="keep_overlap",
        action="store_true",
        help="do NOT exclude shared guides; reproduces the leaked result",
    )
    t.add_argument(
        "--finetune",
        nargs="+",
        default=None,
        metavar="CSV",
        help=(
            "one or more cellular assay CSVs to fine-tune on after "
            "biochemical training; duplicate sites across files are dropped"
        ),
    )
    t.add_argument(
        "--finetune-threshold",
        dest="finetune_threshold",
        type=float,
        default=0.0,
        help="activity threshold for the fine-tuning set (GUIDE-seq uses >0)",
    )
    t.add_argument("--bootstrap", type=int, default=500)
    t.add_argument(
        "--finetune-negative-rate",
        dest="finetune_negative_rate",
        type=float,
        default=None,
        help=(
            "negative keep rate for the cellular stage only; defaults to "
            "--negative-rate, which otherwise drives both stages at once"
        ),
    )
    t.add_argument(
        "--crossfit",
        type=int,
        default=0,
        metavar="K",
        help=(
            "refit stage one K times, holding out each fold of cellular "
            "guides, so its score is out-of-sample where stage two trains; "
            "0 keeps the in-sample feature the published numbers used"
        ),
    )
    t.add_argument(
        "--objective",
        choices=("squared", "logloss"),
        default="squared",
        help=(
            "fit squared error on the binary label, as the published numbers "
            "did, or log loss as a classifier"
        ),
    )
    t.add_argument("--out", default=str(ROOT / "results" / "trueot.tsv"))
    t.set_defaults(func=cmd_trueot)

    ps = sub.add_parser(
        "pssm", help="fit the position-specific substitution model and test once"
    )
    ps.add_argument(
        "--train",
        default=str(
            ROOT / "external" / "crispr_bulge" / "datasets" / "CHANGEseq"
            / "include_on_targets" / "CHANGEseq_CR_Lazzarotto_2020_dataset.csv"
        ),
    )
    ps.add_argument(
        "--test",
        default=str(ROOT / "external" / "crispr_bulge" / "datasets" / "Refined_TrueOT.csv"),
    )
    ps.add_argument("--finetune", nargs="+", required=True, metavar="CSV")
    ps.add_argument("--threshold", type=float, default=100.0)
    ps.add_argument("--finetune-threshold", dest="finetune_threshold", type=float, default=0.0)
    ps.add_argument("--negative-rate", dest="negative_rate", type=float, default=0.3)
    ps.add_argument("--finetune-negative-rate", dest="finetune_negative_rate",
                    type=float, default=1.0)
    ps.add_argument("--max-iter", dest="max_iter", type=int, default=30)
    ps.add_argument("--C", type=float, default=1.0)
    ps.add_argument("--splits", type=int, default=4)
    ps.add_argument(
        "--split-seed",
        dest="split_seed",
        type=int,
        default=0,
        help=(
            "seed for the guide fold assignment, separate from --seed so the "
            "held-out folds stay fixed while the model initialisation varies"
        ),
    )
    ps.add_argument("--cache-dir", dest="cache_dir", default=str(ROOT / "data" / "cache"))
    ps.add_argument("--save-predictions", dest="save_predictions", default=None, metavar="DIR")
    ps.add_argument("--bootstrap", type=int, default=500)
    ps.add_argument("--seed", type=int, default=0)
    ps.add_argument("--out", default=str(ROOT / "results" / "pssm.tsv"))
    ps.set_defaults(func=cmd_pssm)

    dp = sub.add_parser("deep", help="train the sequence model and test once")
    dp.add_argument(
        "--train",
        default=str(
            ROOT / "external" / "crispr_bulge" / "datasets" / "CHANGEseq"
            / "include_on_targets"
            / "CHANGEseq_CR_Lazzarotto_2020_dataset.csv"
        ),
    )
    dp.add_argument(
        "--test",
        default=str(
            ROOT / "external" / "crispr_bulge" / "datasets" / "Refined_TrueOT.csv"
        ),
    )
    dp.add_argument("--finetune", nargs="+", required=True, metavar="CSV")
    dp.add_argument("--threshold", type=float, default=100.0)
    dp.add_argument(
        "--finetune-threshold", dest="finetune_threshold", type=float, default=0.0
    )
    dp.add_argument("--negative-rate", dest="negative_rate", type=float, default=0.3)
    dp.add_argument(
        "--finetune-negative-rate",
        dest="finetune_negative_rate",
        type=float,
        default=1.0,
    )
    dp.add_argument("--epochs", type=int, default=6)
    dp.add_argument("--finetune-epochs", dest="finetune_epochs", type=int, default=8)
    dp.add_argument("--batch-size", dest="batch_size", type=int, default=1024)
    dp.add_argument("--learning-rate", dest="learning_rate", type=float, default=1e-3)
    dp.add_argument(
        "--finetune-lr-scale", dest="finetune_lr_scale", type=float, default=0.2
    )
    dp.add_argument(
        "--loss",
        choices=("rank", "bce", "graded"),
        default="rank",
        help=(
            "stage-two objective. 'rank' is a pairwise logistic surrogate on "
            "stratified batches, which matches AUPR being a ranking "
            "functional; 'bce' is pointwise and is what the first run used"
        ),
    )
    dp.add_argument("--steps", type=int, default=600, help="stage-two steps when loss=rank")
    dp.add_argument(
        "--batch-positives", dest="batch_positives", type=int, default=64
    )
    dp.add_argument(
        "--hard-negatives",
        dest="hard_negatives",
        type=int,
        default=128,
        help=(
            "keep only this many highest-scoring negatives per batch. AP is "
            "damaged only by negatives outranking a positive, so mining moves "
            "the surrogate towards the metric; 0 gives the plain AUC surrogate"
        ),
    )
    dp.add_argument("--eval-every", dest="eval_every", type=int, default=100)
    dp.add_argument(
        "--domain-weight",
        dest="domain_weight",
        action="store_true",
        help=(
            "weight added source rows by a domain discriminator's density "
            "ratio instead of adding them at full strength, which measured "
            "-0.20 on the benchmark"
        ),
    )
    dp.add_argument("--domain-steps", dest="domain_steps", type=int, default=200)
    dp.add_argument(
        "--select-macro",
        dest="select_macro",
        action="store_true",
        help=(
            "choose the restored checkpoint by the mean of per-guide average "
            "precision over the early-stop guides, rather than by average "
            "precision pooled over their rows. The benchmark is reported per "
            "guide, so pooled selection optimises a different quantity: on the "
            "36-guide held-out set a config that came first pooled came sixth "
            "of fourteen per guide. Off by default, since turning it on changes "
            "which weights every run ships"
        ),
    )
    dp.add_argument(
        "--crisprnet",
        default=None,
        metavar="CSV",
        help=(
            "add the CRISPR-Net aggregate to stage two. 13,987 positives "
            "against the cellular fit fold's 1,633, with no benchmark guide "
            "present; held-out cellular guides are excluded from it too"
        ),
    )
    dp.add_argument(
        "--joint",
        action="store_true",
        help=(
            "train on both assays at once with an assay-indicator channel, "
            "instead of sequential transfer, so all 69,438 positives stay in "
            "play rather than the cellular stage's 1,633"
        ),
    )
    dp.add_argument("--width", type=int, default=128)
    dp.add_argument("--dropout", type=float, default=0.2)
    dp.add_argument("--splits", type=int, default=4)
    dp.add_argument(
        "--split-seed",
        dest="split_seed",
        type=int,
        default=0,
        help=(
            "seed for the guide fold assignment, separate from --seed so the "
            "held-out folds stay fixed while the model initialisation varies"
        ),
    )
    dp.add_argument(
        "--cache-dir",
        dest="cache_dir",
        default=str(ROOT / "data" / "cache"),
        help=(
            "where to memoise the encoded pairs. Keyed on a signature over "
            "every input that changes them, so a stale cache is re-read "
            "rather than served; pass an empty string to disable"
        ),
    )
    dp.add_argument("--device", default="auto")
    dp.add_argument("--bootstrap", type=int, default=500)
    dp.add_argument("--seed", type=int, default=0)
    dp.add_argument(
        "--save-predictions",
        dest="save_predictions",
        default=None,
        metavar="DIR",
        help="write the validation-split predictions here, for ensembling",
    )
    dp.add_argument("--out", default=str(ROOT / "results" / "deep.tsv"))
    dp.set_defaults(func=cmd_deep)

    sel = sub.add_parser(
        "select",
        help="choose a configuration on held-out cellular guides, not on the benchmark",
    )
    sel.add_argument(
        "--train",
        default=str(
            ROOT / "external" / "crispr_bulge" / "datasets" / "CHANGEseq"
            / "include_on_targets"
            / "CHANGEseq_CR_Lazzarotto_2020_dataset.csv"
        ),
    )
    # Opened only to read its guide list, so that whatever is selected here
    # can go to the benchmark afterwards without re-opening leakage. No label
    # from this file reaches the selection metric.
    sel.add_argument(
        "--test",
        default=str(
            ROOT / "external" / "crispr_bulge" / "datasets" / "Refined_TrueOT.csv"
        ),
    )
    sel.add_argument("--finetune", nargs="+", required=True, metavar="CSV")
    sel.add_argument("--cfd-weights", dest="cfd_weights", default=str(DEFAULT_CFD_MISMATCH))
    sel.add_argument("--cfd-pam", dest="cfd_pam", default=str(DEFAULT_CFD_PAM))
    sel.add_argument("--threshold", type=float, default=100.0)
    sel.add_argument(
        "--finetune-threshold", dest="finetune_threshold", type=float, default=0.0
    )
    sel.add_argument("--negative-rate", dest="negative_rate", type=float, default=0.3)
    sel.add_argument("--max-iter", dest="max_iter", type=int, default=300)
    sel.add_argument("--splits", type=int, default=4, help="guide folds; one is held out")
    sel.add_argument(
        "--split-seed",
        dest="split_seed",
        type=int,
        default=0,
        help=(
            "seed for the guide fold assignment, separate from --seed so the "
            "held-out folds stay fixed while the model initialisation varies"
        ),
    )
    sel.add_argument(
        "--crossfit-values",
        dest="crossfit_values",
        type=int,
        nargs="+",
        default=[0, 8],
    )
    sel.add_argument(
        "--objectives", nargs="+", default=["squared"], choices=("squared", "logloss")
    )
    sel.add_argument("--basic-features", action="store_true")
    sel.add_argument("--bootstrap", type=int, default=500)
    sel.add_argument("--seed", type=int, default=0)
    sel.add_argument("--out", default=None)
    sel.add_argument(
        "--save-predictions",
        dest="save_predictions",
        default=None,
        metavar="DIR",
        help="write each configuration's validation predictions here",
    )
    sel.set_defaults(func=cmd_select)

    rs = sub.add_parser(
        "rescore", help="recompute a benchmark table from saved predictions"
    )
    rs.add_argument("predictions", help="a .predictions.npz written by trueot")
    rs.add_argument("--bootstrap", type=int, default=500)
    rs.add_argument("--seed", type=int, default=0)
    rs.add_argument("--out", default=None, help="write the table to this TSV")
    rs.set_defaults(func=cmd_rescore)

    cmp_ = sub.add_parser(
        "compare", help="paired bootstrap between two saved prediction files"
    )
    cmp_.add_argument("baseline", help="predictions .npz from the baseline run")
    cmp_.add_argument("candidate", help="predictions .npz from the new run")
    cmp_.add_argument("--bootstrap", type=int, default=500)
    cmp_.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help=(
            "two-sided level for the interval. Lower it when several "
            "configurations were compared against one baseline and the best "
            "was then picked, because a 95%% interval read after that choice "
            "is not a 95%% interval: 0.05 divided by the number of "
            "configurations tried is the Bonferroni level"
        ),
    )
    cmp_.add_argument("--seed", type=int, default=0)
    cmp_.add_argument("--out", default=None, help="write the table to this TSV")
    cmp_.set_defaults(func=cmd_compare)

    b2 = sub.add_parser("bulges", help="score the measured bulge sites")
    b2.add_argument(
        "--measured", default=str(ROOT / "external" / "syseval" / "changeseq.xlsx")
    )
    b2.add_argument("--cfd-weights", dest="cfd_weights", default=str(DEFAULT_CFD_MISMATCH))
    b2.add_argument("--cfd-pam", dest="cfd_pam", default=str(DEFAULT_CFD_PAM))
    b2.set_defaults(func=cmd_bulges)

    v = sub.add_parser(
        "validate", help="measure enumeration recall against planted ground truth"
    )
    add_genome_args(v)
    v.add_argument("--planted", default=str(DEFAULT_PLANTED))
    v.set_defaults(func=cmd_validate)

    s = sub.add_parser("solve", help="build the QUBO and solve it three ways")
    add_genome_args(s)
    add_weight_args(s)
    s.add_argument("--k", type=int, default=3)
    s.add_argument("--n", type=int, default=14, help="candidates kept for the QUBO")
    s.add_argument("--p", type=int, default=3, help="QAOA depth")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_solve)

    b = sub.add_parser("benchmark", help="compare solvers across random instances")
    add_genome_args(b)
    add_weight_args(b)
    b.add_argument("--instances", type=int, default=8)
    b.add_argument("--n", type=int, default=12)
    b.add_argument("--k", type=int, default=3)
    b.add_argument("--p-values", dest="p_values", default="1,2,3")
    b.add_argument(
        "--qaoa-restarts", dest="qaoa_restarts", type=int, default=3,
        help="random restarts per QAOA run, on top of the ramp warm start",
    )
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--out", default=str(DEFAULT_RESULTS))
    b.set_defaults(func=cmd_benchmark)

    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
