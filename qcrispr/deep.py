"""A sequence model for off-target activity, and the encoding it reads.

Why this exists: the gradient-boosted model in this repository reached 0.4642
on refined TrueOT and every lever available to it is spent. Pooling five more
cellular assays, tripling the negatives and changing the objective all failed
to beat it, and the one intervention that survived correction was a fix to
stacking rather than extra capacity. The published state of the art, 0.535,
is a deep sequence model. The remaining gap is architectural.

What the trees cannot see: they get 49 summary features, so a mismatch at
position 12 is a feature but the *base* context around it is lost. A
convolution over the aligned pair sees position, identity and neighbourhood
together, which is what lets a sequence model learn that a G:T wobble next to
a run of matches behaves unlike the same substitution in isolation.

The alignment is read as given rather than reconstructed. `Align.sgRNA` and
`Align.off-target` carry gaps explicitly, so a bulge is a position where one
strand has no base, and nothing has to be guessed.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

# 0-3 are the bases, 4 is a gap in the alignment, 5 is padding or an
# ambiguous base. The PAM's N in a guide string lands on 5.
BASES = {"A": 0, "C": 1, "G": 2, "T": 3, "-": 4}
N_SYMBOLS = 6
WINDOW = 24  # 23nt protospacer plus PAM, or 24 with one DNA bulge

# Channels per position: guide symbol, target symbol, and a mismatch flag.
N_CHANNELS = 2 * N_SYMBOLS + 1


def encode_pair(aligned_guide: str, aligned_target: str) -> tuple[np.ndarray, np.ndarray]:
    """Two length-24 symbol arrays, right-aligned so the PAM lines up.

    Right-aligned rather than left, because the PAM sits at the 3' end and
    PAM-proximal position is the strongest known determinant of cutting. Left
    alignment would shift every position by one whenever a bulge lengthens the
    sequence, so a convolution would see position 17 of a 23mer and position 17
    of a 24mer as the same place when they are not.
    """
    guide = np.full(WINDOW, 5, dtype=np.uint8)
    target = np.full(WINDOW, 5, dtype=np.uint8)
    offset = WINDOW - len(aligned_guide)
    for i, (g, t) in enumerate(zip(aligned_guide.upper(), aligned_target.upper())):
        guide[offset + i] = BASES.get(g, 5)
        target[offset + i] = BASES.get(t, 5)
    return guide, target


def row_key(row) -> np.uint64:
    """A stable 64-bit identity for one measured alignment.

    Two pipelines reading the same CSVs keep different row sets: the tabular
    loader drops alignments whose gap falls inside the PAM, the sequence
    loader keeps them. So "same guides" does not mean "same rows", and
    averaging or comparing two models' scores needs an explicit join rather
    than an assumption about ordering. This has been got wrong three times in
    this project, once on the benchmark itself.

    CRC32 of the concatenated identity fields, in two halves, because Python's
    built-in hash is salted per process and would not match across runs.
    """
    import zlib

    payload = "\x1f".join(
        (
            row["sgRNA"],
            row["chrom"],
            row["Align.chromStart"],
            row["Align.strand"],
            row["Align.sgRNA"],
            row["Align.off-target"],
        )
    ).encode()
    low = zlib.crc32(payload) & 0xFFFFFFFF
    high = zlib.crc32(payload[::-1]) & 0xFFFFFFFF
    return np.uint64((high << 32) | low)


def load_pairs(
    paths,
    label_column: str,
    threshold: float | None = None,
    negative_rate: float = 1.0,
    seed: int = 0,
    exclude_guides: set[str] | None = None,
    dedupe: bool = True,
    stats: dict | None = None,
):
    """Encode aligned pairs from the measured CSVs.

    Deduplication and subsampling follow `data.load_aligned_csvs` exactly,
    including the key being guide plus position plus alignment and the
    duplicate check running before the subsampling draw. Both of those were
    bugs here once, and a second loader that repeats them would be worse than
    no second loader.
    """
    rng = np.random.default_rng(seed)
    guides: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    labels: list[int] = []
    guide_ids: list[int] = []
    guide_index: dict[str, int] = {}
    position: dict[tuple, int] = {}
    dropped: set[tuple] = set()
    keys: list[np.uint64] = []
    values: list[float] = []
    skipped = 0

    for path in paths:
        with open(path, newline="") as handle:
            for row in csv.DictReader(handle):
                if exclude_guides and row["sgRNA"] in exclude_guides:
                    continue
                raw = row.get(label_column)
                if raw is None or raw == "":
                    skipped += 1
                    continue
                value = float(raw)
                label = int(value > threshold) if threshold is not None else int(value)

                key = (
                    row["sgRNA"],
                    row["chrom"],
                    row["Align.chromStart"],
                    row["Align.strand"],
                    row["Align.sgRNA"],
                    row["Align.off-target"],
                )
                if dedupe:
                    seen_at = position.get(key)
                    if seen_at is not None:
                        if label > labels[seen_at]:
                            labels[seen_at] = label
                        continue
                    if key in dropped:
                        if label == 0:
                            continue
                        dropped.discard(key)

                if label == 0 and negative_rate < 1.0 and rng.random() >= negative_rate:
                    if dedupe:
                        dropped.add(key)
                    continue

                aligned_guide = row["Align.sgRNA"]
                aligned_target = row["Align.off-target"]
                if not aligned_guide or not aligned_target:
                    skipped += 1
                    continue
                if len(aligned_guide) != len(aligned_target) or len(aligned_guide) > WINDOW:
                    skipped += 1
                    continue

                g, t = encode_pair(aligned_guide, aligned_target)
                guide = row["sgRNA"]
                if guide not in guide_index:
                    guide_index[guide] = len(guide_index)
                if dedupe:
                    position[key] = len(guides)
                guides.append(g)
                targets.append(t)
                labels.append(label)
                guide_ids.append(guide_index[guide])
                keys.append(row_key(row))
                # The raw readout, not just its thresholded form. A site with
                # 2,000 reads and one with 1 read are both label 1, yet they
                # are very different evidence of cleavage. Graded supervision
                # needs the magnitude back.
                values.append(value)

    if stats is not None:
        stats["row_keys"] = np.asarray(keys, dtype=np.uint64)
        stats["guides"] = len(guide_index)
        stats["values"] = np.asarray(values, dtype=np.float64)

    return (
        np.stack(guides) if guides else np.zeros((0, WINDOW), np.uint8),
        np.stack(targets) if targets else np.zeros((0, WINDOW), np.uint8),
        np.asarray(labels, dtype=np.int8),
        np.asarray(guide_ids, dtype=np.int32),
        [g for g, _ in sorted(guide_index.items(), key=lambda kv: kv[1])],
        skipped,
    )


def to_channels(guides: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """(n, 24) symbol pairs to (n, 25, 24) float32 channels.

    Built here rather than stored, because one-hot at 25 channels costs 25x
    the memory of the symbol arrays and 1.4M rows do not need to be held that
    way.
    """
    n = guides.shape[0]
    out = np.zeros((n, N_CHANNELS, WINDOW), dtype=np.float32)
    rows = np.arange(n)[:, None]
    cols = np.arange(WINDOW)[None, :]
    out[rows, guides.astype(np.int64), cols] = 1.0
    out[rows, N_SYMBOLS + targets.astype(np.int64), cols] = 1.0
    # A mismatch channel is redundant in principle and useful in practice: it
    # saves the first layer from having to learn equality across 36 symbol
    # combinations.
    out[:, -1, :] = (guides != targets).astype(np.float32)
    return out


def build_model(channels: int = N_CHANNELS, width: int = 128, dropout: float = 0.2):
    """A dilated 1D convolution stack over the aligned pair.

    Dilations of 1, 2 and 4 give the last layer a receptive field covering the
    whole 24-position window, so a prediction can depend on the arrangement of
    mismatches rather than only their count. That is the thing the 49 summary
    features cannot express.

    Mean and max pooling are concatenated. Max alone finds the single worst
    position, mean alone measures overall load, and off-target activity
    depends on both.
    """
    import torch.nn as nn

    def block(in_c: int, out_c: int, kernel: int, dilation: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv1d(
                in_c,
                out_c,
                kernel,
                padding=dilation * (kernel - 1) // 2,
                dilation=dilation,
            ),
            nn.BatchNorm1d(out_c),
            nn.ReLU(),
        )

    class OffTargetCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.features = nn.Sequential(
                block(channels, width, 5, 1),
                block(width, width, 3, 2),
                block(width, width, 3, 4),
            )
            self.head = nn.Sequential(
                nn.Linear(2 * width, width),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(width, 1),
            )

        def forward(self, x):
            import torch

            h = self.features(x)
            pooled = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)
            return self.head(pooled).squeeze(1)

    return OffTargetCNN()


def pick_device(requested: str = "auto"):
    import torch

    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def predict(model, guides, targets, device, batch_size: int = 8192) -> np.ndarray:
    import torch

    model.eval()
    out = np.empty(guides.shape[0], dtype=np.float64)
    with torch.no_grad():
        for start in range(0, guides.shape[0], batch_size):
            stop = start + batch_size
            x = torch.from_numpy(
                to_channels(guides[start:stop], targets[start:stop])
            ).to(device)
            out[start:stop] = model(x).float().cpu().numpy()
    return out


def _selection_score(labels, scores, guide_ids=None, min_positives=1):
    """The quantity the best checkpoint is chosen by.

    Pooled average precision when no guide ids are given, which is what every
    trainer here did unconditionally. With ids, the per-guide mean instead.

    Checkpoint selection is a measurement like any other, and it was being
    taken with the wrong instrument: the benchmark is reported per guide while
    the restored "best step" was the one that ranked best across guides. The
    two are not the same objective, because a score offset that is constant
    within a guide is free per guide and close to fatal pooled.

    UNMEASURED at the time of writing. Reached only via --select-macro, which
    is off by default, so every number already in this repo reproduces.
    """
    from .evaluate import average_precision, macro_average_precision

    if guide_ids is None:
        return average_precision(labels, scores)
    return macro_average_precision(labels, scores, guide_ids, min_positives)


def train(
    model,
    guides,
    targets,
    labels,
    device,
    *,
    epochs: int = 8,
    batch_size: int = 1024,
    learning_rate: float = 1e-3,
    pos_weight: float | None = None,
    seed: int = 0,
    validation: tuple | None = None,
    validation_guides=None,
    log=print,
):
    """Train with BCE, reporting validation AUPR per epoch when given one.

    `pos_weight` defaults to the empirical imbalance, capped. Uncapped it
    reaches several thousand here, which makes the gradient from a handful of
    positives dominate every batch and the model collapses to predicting the
    positive class everywhere.

    The best epoch is selected by validation AUPR, not by loss. Loss is a
    calibration measure and the benchmark is a ranking measure, and this
    project already has one result showing those disagree sharply: a log-loss
    classifier scored 0.3087 against 0.4273 for squared error.
    """
    import torch
    import torch.nn as nn

    from .evaluate import average_precision

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = guides.shape[0]
    positives = int(labels.sum())
    if pos_weight is None:
        pos_weight = min(50.0, (n - positives) / max(1, positives))
    log(f"  pos_weight {pos_weight:.1f} (imbalance 1:{(n - positives) / max(1, positives):.0f})")

    model = model.to(device)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight, device=device)
    )
    optimiser = torch.optim.Adam(model.parameters(), lr=learning_rate)

    best_score = -np.inf
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(n)
        total = 0.0
        for start in range(0, n, batch_size):
            index = order[start : start + batch_size]
            x = torch.from_numpy(to_channels(guides[index], targets[index])).to(device)
            y = torch.from_numpy(labels[index].astype(np.float32)).to(device)
            optimiser.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimiser.step()
            total += float(loss.detach()) * len(index)

        message = f"  epoch {epoch}/{epochs}  loss {total / n:.5f}"
        if validation is not None:
            v_guides, v_targets, v_labels = validation
            scores = predict(model, v_guides, v_targets, device)
            score = _selection_score(v_labels, scores, validation_guides)
            message += f"  val AUPR {score:.4f}"
            if score > best_score:
                best_score = score
                best_state = {
                    k: v.detach().clone() for k, v in model.state_dict().items()
                }
                message += "  *"
        log(message)

    if validation is not None:
        model.load_state_dict(best_state)
        log(f"  restored best epoch, val AUPR {best_score:.4f}")
    return model, best_score


def batch_positive_probability(n_rows: int, n_positives: int, batch_size: int) -> float:
    """Chance a uniform batch contains at least one positive.

    Worth computing rather than assuming. Cellular training here is 2,467
    positives in 5,620,919 rows, so a batch of 1024 holds 0.449 positives on
    average and misses entirely about 64% of the time. Those steps can only
    push scores down: they carry no information about what cutting looks like,
    so roughly two thirds of the compute does nothing but reinforce the prior.
    """
    rate = n_positives / max(1, n_rows)
    return float(1.0 - (1.0 - rate) ** batch_size)


def stratified_batches(
    labels: np.ndarray, n_pos: int, n_neg: int, rng, steps: int, weights=None
):
    """Yield index arrays holding exactly n_pos positives and n_neg negatives.

    Uniform sampling at this imbalance wastes most steps. Fixing the per-batch
    composition makes every step carry positive signal, which changes the
    effective sample size of the whole run rather than the architecture.

    Positives are drawn with replacement because there are only a few thousand
    of them and a pass that used each once would be over in two steps.
    """
    pos_index = np.flatnonzero(labels == 1)
    neg_index = np.flatnonzero(labels == 0)
    # Importance weights, when given, bias WHICH positives are drawn. They are
    # applied to positives only: the density ratio estimated by the domain
    # discriminator is about which rows resemble the target distribution, and
    # at 1:2278 the negatives are so plentiful that reweighting them changes
    # the gradient far less than it changes the variance.
    pos_p = None
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)[pos_index]
        total = w.sum()
        if total > 0:
            pos_p = w / total
    for _ in range(steps):
        yield np.concatenate(
            [
                rng.choice(pos_index, size=n_pos, replace=True, p=pos_p),
                rng.choice(neg_index, size=n_neg, replace=False),
            ]
        )


def pairwise_ranking_loss(scores, n_pos: int, hard_negatives: int = 0):
    """Logistic loss over (positive, negative) score differences.

    Average precision decomposes as

        AP = (1/P) * sum over positives of precision at that positive's rank

    so a positive is damaged only by negatives ranked above it. A pointwise
    loss weights all negatives alike and a plain pairwise loss weights all
    P*N pairs alike, while AP puts almost all its mass on the few negatives
    that outrank a positive. `hard_negatives` restricts each batch to its
    highest-scoring negatives, which moves the surrogate towards the quantity
    actually being measured.

    With hard_negatives at 0 this is the usual AUC surrogate, which is the
    right thing to compare against rather than assume.
    """
    import torch
    import torch.nn.functional as functional

    positive = scores[:n_pos]
    negative = scores[n_pos:]
    if hard_negatives and hard_negatives < negative.numel():
        negative = torch.topk(negative, hard_negatives).values
    # softplus(neg - pos) is log(1 + exp(-(pos - neg))), summed over all pairs.
    return functional.softplus(negative[None, :] - positive[:, None]).mean()


def train_ranking(
    model,
    guides,
    targets,
    labels,
    device,
    *,
    steps: int = 600,
    n_pos: int = 64,
    n_neg: int = 960,
    hard_negatives: int = 128,
    learning_rate: float = 1e-3,
    seed: int = 0,
    validation: tuple | None = None,
    validation_guides=None,
    eval_every: int = 100,
    weights=None,
    log=print,
):
    """Train on a ranking surrogate with stratified batches.

    Progress is measured in optimiser steps rather than epochs, because an
    epoch is not a meaningful unit once batches are drawn by class: positives
    are sampled with replacement and negatives are not exhausted.
    """
    import torch

    from .evaluate import average_precision

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n_rows = guides.shape[0]
    positives = int(labels.sum())
    log(
        f"  {positives:,} positives in {n_rows:,} rows; a uniform batch of "
        f"{n_pos + n_neg} would contain one "
        f"{batch_positive_probability(n_rows, positives, n_pos + n_neg):.1%} "
        f"of the time, stratified batches contain {n_pos}"
    )
    if hard_negatives:
        log(f"  hard-negative mining: top {hard_negatives} of {n_neg} per batch")

    model = model.to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=learning_rate)

    best_score = -np.inf
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    running = 0.0
    if weights is not None:
        log("  sampling positives by importance weight, not uniformly")
    for step, index in enumerate(
        stratified_batches(labels, n_pos, n_neg, rng, steps, weights=weights), 1
    ):
        model.train()
        x = torch.from_numpy(to_channels(guides[index], targets[index])).to(device)
        optimiser.zero_grad()
        loss = pairwise_ranking_loss(model(x), n_pos, hard_negatives)
        loss.backward()
        optimiser.step()
        running += float(loss.detach())

        if step % eval_every == 0 or step == steps:
            message = f"  step {step}/{steps}  loss {running / eval_every:.5f}"
            running = 0.0
            if validation is not None:
                v_guides, v_targets, v_labels = validation
                score = _selection_score(
                    v_labels,
                    predict(model, v_guides, v_targets, device),
                    validation_guides,
                )
                message += f"  val AUPR {score:.4f}"
                if score > best_score:
                    best_score = score
                    best_state = {
                        k: v.detach().clone() for k, v in model.state_dict().items()
                    }
                    message += "  *"
            log(message)

    if validation is not None:
        model.load_state_dict(best_state)
        log(f"  restored best step, val AUPR {best_score:.4f}")
    return model, best_score


def cache_signature(
    paths,
    label_column: str,
    threshold: float | None,
    negative_rate: float,
    seed: int,
    exclude_guides: set[str] | None,
    dedupe: bool,
) -> str:
    """Everything that changes what `load_pairs` returns, as one string.

    A cache keyed on the filename alone is a loaded gun: change the negative
    rate or the exclusion set, reload the old arrays, and the run trains on
    data that does not match what it claims to. This project has already
    produced one result from quietly corrupted training data, so the cache
    refuses to load unless every input matches, including each file's size and
    modification time.
    """
    import hashlib

    parts = [
        # Bump when the stored payload changes shape. This has now been needed
        # three times, each because a new stats field was added while the cache
        # enumerated fields by name and silently dropped it. The payload below
        # is now written generically from the stats dict, so a new field
        # travels with the cache; this tag still guards against older files.
        "v3",
        label_column,
        repr(threshold),
        f"{negative_rate!r}",
        str(seed),
        str(int(dedupe)),
        str(WINDOW),
    ]
    for path in sorted(str(p) for p in paths):
        stat = Path(path).stat()
        parts.append(f"{path}:{stat.st_size}:{int(stat.st_mtime)}")
    guides = sorted(exclude_guides) if exclude_guides else []
    parts.append(hashlib.sha256("|".join(guides).encode()).hexdigest()[:16])
    return hashlib.sha256("||".join(parts).encode()).hexdigest()


def load_pairs_cached(
    cache_path,
    paths,
    label_column: str,
    threshold: float | None = None,
    negative_rate: float = 1.0,
    seed: int = 0,
    exclude_guides: set[str] | None = None,
    dedupe: bool = True,
    stats: dict | None = None,
    log=print,
):
    """`load_pairs`, memoised on disk behind a signature check."""
    signature = cache_signature(
        paths, label_column, threshold, negative_rate, seed, exclude_guides, dedupe
    )
    cache = Path(cache_path) if cache_path else None

    if cache is not None and cache.exists():
        stored = np.load(cache, allow_pickle=False)
        if str(stored["signature"]) == signature:
            log(f"  loaded from cache {cache.name}")
            if stats is not None:
                # Restore every stats field the cache carries, rather than a
                # hard-coded list that goes stale whenever one is added.
                for key in stored.files:
                    if key.startswith("stat_"):
                        value = stored[key]
                        stats[key[5:]] = (
                            value.item() if value.ndim == 0 else value
                        )
            return (
                stored["guides"],
                stored["targets"],
                stored["labels"],
                stored["guide_ids"],
                [str(g) for g in stored["names"]],
                int(stored["skipped"]),
            )
        log(f"  cache {cache.name} does not match these inputs, re-reading")

    own_stats: dict = {}
    result = load_pairs(
        paths,
        label_column,
        threshold=threshold,
        negative_rate=negative_rate,
        seed=seed,
        exclude_guides=exclude_guides,
        dedupe=dedupe,
        stats=own_stats,
    )
    if stats is not None:
        stats.update(own_stats)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache,
            signature=np.array(signature),
            guides=result[0],
            targets=result[1],
            labels=result[2],
            guide_ids=result[3],
            names=np.array(result[4]),
            skipped=np.array(result[5]),
            **{f"stat_{k}": np.asarray(v) for k, v in own_stats.items()},
        )
        log(f"  wrote cache {cache.name}")
    return result


def with_assay_channel(x: np.ndarray, assay: float) -> np.ndarray:
    """Append a constant channel marking which assay a row came from.

    Joint training needs the model to share a representation across assays
    while still being able to shift its output per assay, because a
    biochemical read and a cellular read do not mean the same thing. One
    constant channel is the cheapest way to let every layer condition on it.
    """
    n, _, length = x.shape
    marker = np.full((n, 1, length), assay, dtype=np.float32)
    return np.concatenate([x, marker], axis=1)


def train_joint(
    model,
    assays,
    device,
    *,
    steps: int = 800,
    n_pos: int = 64,
    n_neg: int = 960,
    hard_negatives: int = 128,
    learning_rate: float = 1e-3,
    seed: int = 0,
    validation: tuple | None = None,
    validation_guides=None,
    eval_every: int = 100,
    log=print,
):
    """Train on several assays at once, with ranking pairs kept within assay.

    The motivation is positive scarcity. The cellular stage has 1,633
    positives, which is what sets both the accuracy ceiling and the seed
    variance measured at sd 0.038 on a held-out fold. The biochemical assay has
    67,805. Sequential transfer uses those once and then discards them;
    training jointly keeps all 69,438 in play.

    Every batch is drawn from ONE assay. That is not an optimisation, it is
    required: the pairwise loss compares positives against negatives inside the
    batch, and a biochemical positive ranked against a cellular negative is a
    comparison between two different definitions of active. Mixing them would
    have the model learn the assay boundary instead of the biology.

    `assays` is a list of (name, guides, targets, labels, marker) tuples where
    marker is the constant channel value identifying that assay.

    MEASURED OUTCOME: this loses badly to sequential transfer. Validation AUPR
    0.2803 against 0.5084, clean fold 0.3570 against 0.6406, benchmark 0.3084
    against 0.5006. Validation peaks at the first evaluation and collapses to
    0.0465 while training loss keeps falling.

    The reason is structural rather than a weighting that needs tuning. The
    sqrt(positives) mix gives the biochemical assay 88% of batches, so the
    model learns that task and one conditioning channel cannot pull it back.
    Sequential transfer wins precisely because fine-tuning ENDS on the target
    distribution: the model's last update is cellular. Joint training keeps
    dragging it toward the source, and with the target holding 2.4% of the
    positives any mix either drowns the target or wastes the source.

    Kept as a measured negative result. Do not reach for multi-task training
    on an assay pair this imbalanced without first fixing the imbalance.
    """
    import torch

    from .evaluate import average_precision

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = model.to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=learning_rate)

    for name, guides, _, labels, marker in assays:
        positives = int(labels.sum())
        log(
            f"  {name}: {guides.shape[0]:,} rows, {positives:,} positives, "
            f"marker {marker:g}"
        )
    total_positives = sum(int(a[3].sum()) for a in assays)
    log(f"  {total_positives:,} positives in play against 1,633 for the cellular stage alone")

    # Sample assays in proportion to sqrt(positives), so the large biochemical
    # set dominates the representation without the small cellular set being
    # visited too rarely to shape the head.
    weights = np.array([np.sqrt(int(a[3].sum())) for a in assays], dtype=np.float64)
    weights /= weights.sum()
    log(f"  batch mix by sqrt(positives): {dict(zip([a[0] for a in assays], weights.round(3)))}")

    best_score, best_state = -np.inf, {
        k: v.detach().clone() for k, v in model.state_dict().items()
    }
    running = 0.0
    for step in range(1, steps + 1):
        which = rng.choice(len(assays), p=weights)
        _, guides, targets, labels, marker = assays[which]
        pos_index = np.flatnonzero(labels == 1)
        neg_index = np.flatnonzero(labels == 0)
        index = np.concatenate(
            [
                rng.choice(pos_index, size=n_pos, replace=True),
                rng.choice(neg_index, size=n_neg, replace=False),
            ]
        )
        batch = with_assay_channel(to_channels(guides[index], targets[index]), marker)

        model.train()
        optimiser.zero_grad()
        loss = pairwise_ranking_loss(
            model(torch.from_numpy(batch).to(device)), n_pos, hard_negatives
        )
        loss.backward()
        optimiser.step()
        running += float(loss.detach())

        if step % eval_every == 0 or step == steps:
            message = f"  step {step}/{steps}  loss {running / eval_every:.5f}"
            running = 0.0
            if validation is not None:
                v_guides, v_targets, v_labels, v_marker = validation
                scores = predict_joint(
                    model, v_guides, v_targets, v_marker, device
                )
                score = _selection_score(v_labels, scores, validation_guides)
                message += f"  val AUPR {score:.4f}"
                if score > best_score:
                    best_score = score
                    best_state = {
                        k: v.detach().clone() for k, v in model.state_dict().items()
                    }
                    message += "  *"
            log(message)

    if validation is not None:
        model.load_state_dict(best_state)
        log(f"  restored best step, val AUPR {best_score:.4f}")
    return model, best_score


def predict_joint(model, guides, targets, marker: float, device, batch_size: int = 8192):
    import torch

    model.eval()
    out = np.empty(guides.shape[0], dtype=np.float64)
    with torch.no_grad():
        for start in range(0, guides.shape[0], batch_size):
            stop = start + batch_size
            x = with_assay_channel(
                to_channels(guides[start:stop], targets[start:stop]), marker
            )
            out[start:stop] = model(torch.from_numpy(x).to(device)).float().cpu().numpy()
    return out


def load_crisprnet(
    path,
    negative_rate: float = 1.0,
    seed: int = 0,
    exclude_guides: set[str] | None = None,
    log=print,
):
    """Load the CRISPR-Net aggregate, which has a different schema.

    Why it matters: this file carries 13,987 positives across 173 guides,
    against the 2,467 across 108 that the pooled cellular assays give, and
    1,053 of its 1,087 guides appear in no other dataset here. None of the ten
    refined-TrueOT benchmark guides appear in it at all, so every positive is
    usable without a leakage exclusion. Positive scarcity is the binding
    constraint on this project and this is the only source found that relieves
    it.

    The schema is study, sgRNA, Align.sgRNA, Align.off-target, reads, label.
    Note what is MISSING: no chromosome, position or strand. So the row
    identity used everywhere else in this package cannot be computed, and two
    genuinely distinct genomic sites that happen to share a guide, an alignment
    and a study are indistinguishable here. Deduplication is therefore NOT
    applied: collapsing on sequence alone was measured earlier in this project
    to merge 775,499 FullGUIDEseq rows sitting at entirely distinct positions,
    and without coordinates there is no way to tell that case apart from a true
    duplicate. Each row is treated as one observation.

    `label` is already binary, so no read threshold is applied.

    MEASURED OUTCOME, and it refutes the reasoning above. Adding this to stage
    two takes its positives from 1,257 to 12,740 and makes every measurement
    worse: validation 0.3906 against 0.5084, clean fold 0.2977 against 0.6406,
    benchmark 0.3984 against 0.5006. The leakage assertion passes, so this is
    the data hurting rather than contamination.

    The conclusion is that positive COUNT was never the constraint. Positives
    from the target distribution were. Across ten interventions in this
    project, everything that added positives from a different distribution
    failed or did harm roughly in proportion to how much it added -- pooled
    assays +0.027, every negative +0.030, biochemical jointly -0.33, this
    -0.20 -- while the one intervention that survived multiplicity correction
    added no data at all and merely used the target-distribution data
    correctly (cross-fitting the stage-one feature, +0.075 on mismatch sites).

    Kept as a measured negative result, and as the reason not to go looking
    for more public assay data: CIRCLE-seq, SITE-seq and DISCOVER-seq are
    further different distributions, and this file is the cheapest available
    test of whether that direction pays. It does not.
    """
    import csv

    rng = np.random.default_rng(seed)
    guides: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    labels: list[int] = []
    guide_ids: list[int] = []
    guide_index: dict[str, int] = {}
    skipped = 0

    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            guide = row["sgRNA"]
            if exclude_guides and guide in exclude_guides:
                continue
            label = int(float(row["label"]) > 0)
            if label == 0 and negative_rate < 1.0 and rng.random() >= negative_rate:
                continue

            aligned_guide = row["Align.sgRNA"]
            aligned_target = row["Align.off-target"]
            if (
                not aligned_guide
                or not aligned_target
                or len(aligned_guide) != len(aligned_target)
                or len(aligned_guide) > WINDOW
            ):
                skipped += 1
                continue

            g, t = encode_pair(aligned_guide, aligned_target)
            if guide not in guide_index:
                guide_index[guide] = len(guide_index)
            guides.append(g)
            targets.append(t)
            labels.append(label)
            guide_ids.append(guide_index[guide])

    log(
        f"  {len(guides):,} rows, {sum(labels):,} active, "
        f"{len(guide_index)} guides, {skipped:,} skipped"
    )
    return (
        np.stack(guides) if guides else np.zeros((0, WINDOW), np.uint8),
        np.stack(targets) if targets else np.zeros((0, WINDOW), np.uint8),
        np.asarray(labels, dtype=np.int8),
        np.asarray(guide_ids, dtype=np.int32),
        [g for g, _ in sorted(guide_index.items(), key=lambda kv: kv[1])],
        skipped,
    )


def domain_weights(
    target_g,
    target_t,
    source_g,
    source_t,
    source_guide_ids,
    device,
    *,
    steps: int = 200,
    batch: int = 512,
    width: int = 64,
    learning_rate: float = 1e-3,
    seed: int = 0,
    clip: float = 10.0,
    log=print,
):
    """Importance weights for source rows under covariate shift.

    The motivation is a measured failure. Adding CrisprNet's 11,483 positives
    to stage two dropped the benchmark from 0.5006 to 0.3984, and adding the
    biochemical assay jointly dropped it to 0.3084. Off-distribution positives
    do harm in proportion to how many are added. The textbook response is not
    to discard them but to reweight: under covariate shift the correct weight
    for a source point is the density ratio p_target(x) / p_source(x), and a
    discriminator trained to separate the two domains estimates exactly that,
    because for a balanced classifier p(target|x) / p(source|x) equals that
    ratio up to the prior.

    Weights are aggregated PER GUIDE rather than per row. Off-target activity
    is strongly guide-specific, so a guide is the natural unit of distribution
    membership, and per-row weights at this imbalance would be dominated by
    whichever rows the discriminator happened to overfit.

    Returns one weight per source guide, normalised to mean 1 and clipped. The
    clip matters: an unclipped density ratio has unbounded variance and a
    handful of guides would take over the sampling.

    MEASURED OUTCOME, and it is the mechanistic answer this project was
    missing. The discriminator judged 13 of 1,071 CrisprNet guides target-like;
    weights came back min 0.964, MEDIAN 0.964, max 8.407, so 98.8% of source
    guides sit at the floor. The two domains are almost perfectly separable.

    Importance weighting under covariate shift requires common support. Where
    p_target is near zero and p_source is appreciable, the density ratio is
    near zero almost everywhere and no reweighting can transfer anything. That
    is not a tuning problem and no domain-adaptation method fixes it.

    The run also shows the trap. Weighting RAISED early-stop validation from
    0.3906 to 0.4778 while LOWERING the clean fold from 0.2977 to 0.2404 and
    the benchmark from 0.3984 to 0.2868, because the weights are fitted using
    the same target rows early stopping scores. Reporting validation alone
    would have made this look like a breakthrough.

    Conclusion for anyone continuing: the ceiling on this benchmark is set by
    how many individually-validated cellular positives exist, roughly 100 in
    the benchmark and 2,467 across its source assays. Eleven interventions were
    measured here; the only one that survived multiplicity correction added no
    data and merely used the target-distribution data correctly.
    """
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    discriminator = build_model(width=width, dropout=0.1).to(device)
    optimiser = torch.optim.Adam(discriminator.parameters(), lr=learning_rate)
    criterion = nn.BCEWithLogitsLoss()

    n_t, n_s = target_g.shape[0], source_g.shape[0]
    half = batch // 2
    log(f"  discriminator: {n_t:,} target rows vs {n_s:,} source rows, {steps} steps")
    for step in range(1, steps + 1):
        ti = rng.integers(0, n_t, half)
        si = rng.integers(0, n_s, half)
        x = np.concatenate(
            [to_channels(target_g[ti], target_t[ti]),
             to_channels(source_g[si], source_t[si])]
        )
        y = np.concatenate([np.ones(half, np.float32), np.zeros(half, np.float32)])
        discriminator.train()
        optimiser.zero_grad()
        loss = criterion(
            discriminator(torch.from_numpy(x).to(device)),
            torch.from_numpy(y).to(device),
        )
        loss.backward()
        optimiser.step()
        if step % max(1, steps // 4) == 0:
            log(f"    step {step}/{steps}  loss {float(loss.detach()):.4f}")

    logits = predict(discriminator, source_g, source_t, device)
    ratio = np.exp(np.clip(logits, -np.log(clip), np.log(clip)))

    n_guides = int(source_guide_ids.max()) + 1
    sums = np.bincount(source_guide_ids, weights=ratio, minlength=n_guides)
    counts = np.bincount(source_guide_ids, minlength=n_guides).astype(np.float64)
    per_guide = np.divide(sums, np.maximum(counts, 1.0))
    per_guide = np.clip(per_guide, 1.0 / clip, clip)
    per_guide /= per_guide.mean()
    log(
        f"  per-guide weights: min {per_guide.min():.3f} "
        f"median {np.median(per_guide):.3f} max {per_guide.max():.3f}"
    )
    log(f"  {int((per_guide > 1.0).sum())} of {n_guides} source guides look target-like")
    return per_guide


def graded_ranking_loss(scores, gains, hard_negatives: int = 0):
    """Pairwise logistic loss weighted by the gap in graded relevance.

    The binary loss asks only that positives outrank negatives. It cannot see
    that a site with 2,000 reads is stronger evidence than one with 1 read,
    though the measured data says so, and it discards every positive-positive
    ordering. With 1,257 cellular positives that is roughly 790,000 ordered
    pairs of information thrown away.

    This weights each pair by the difference in gain, gain = log1p(reads), so
    the penalty for inverting a pair scales with how wrong the inversion is.
    That is the LambdaRank idea: a graded target with a pairwise surrogate.

    Crucially this adds supervision from data already ON the target
    distribution, rather than importing off-support data. Eleven interventions
    in this project added data from other distributions and all failed; the
    domain discriminator later showed why, finding almost no common support.
    Graded supervision is the remaining direction that result does not rule
    out.
    """
    import torch
    import torch.nn.functional as functional

    order = torch.argsort(gains, descending=True)
    scores, gains = scores[order], gains[order]
    gap = gains[:, None] - gains[None, :]
    upper = gap > 0  # i genuinely outranks j
    if not bool(upper.any()):
        return scores.sum() * 0.0

    margin = scores[None, :] - scores[:, None]  # s_j - s_i
    losses = functional.softplus(margin) * gap
    if hard_negatives:
        flat = losses[upper]
        k = min(hard_negatives, flat.numel())
        return torch.topk(flat, k).values.mean()
    return losses[upper].sum() / gap[upper].sum()


def train_graded(
    model,
    guides,
    targets,
    labels,
    reads,
    device,
    *,
    steps: int = 1200,
    n_pos: int = 64,
    n_neg: int = 960,
    hard_negatives: int = 0,
    learning_rate: float = 1e-3,
    seed: int = 0,
    validation: tuple | None = None,
    validation_guides=None,
    eval_every: int = 100,
    log=print,
):
    """Train on graded read counts rather than thresholded labels.

    Same stratified batching as `train_ranking`, so every step still carries
    positive signal at 1:2278 imbalance. The difference is the target: gains
    are log1p(reads) for measured sites and 0 for undetected ones, so the loss
    sees the ordering WITHIN the positives as well as positives against
    negatives.

    This is the one lever the common-support result does not rule out. Eleven
    earlier interventions added data from other distributions and all failed,
    and the domain discriminator found almost no overlap to transfer across.
    Read counts are already in the target-distribution data and currently
    thrown away by `label = reads > 0`.

    MEASURED OUTCOME: it helps. On the matched clean fold, 376 positives, same
    seed, with the stage-one leak fixed: 0.5178 against 0.4525 for binary
    ranking, a paired +0.0653 [+0.0380, +0.0915] with 100% of replicates
    favouring it, clearing zero at the Bonferroni level for four comparisons.

    THIS DOCSTRING PREVIOUSLY SAID THE OPPOSITE, with a confident mechanism
    attached, and both were wrong. The earlier measurement had cmd_deep loading
    the biochemical corpus before the guide split, so stage one trained on the
    evaluation guides. Under that leak graded reading scored 0.4714 against
    0.6548 and looked decisively worse, and the explanation written here was
    that AP counts positives equally while log-reads over-weight strong sites.
    That was an explanation for an artifact.

    Two lessons. The leak did not affect the two losses equally, so the common
    assumption that a shared confound cancels in a difference is false here:
    the verdict inverted from -0.1834 to +0.0653. And a plausible mechanism is
    not evidence. The mechanism above was arithmetically true (log1p(2000) is
    11.4x log1p(1)) and still did not describe what was happening.
    """
    import torch

    from .evaluate import average_precision

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    gains_all = np.log1p(np.maximum(reads, 0.0))
    positives = int((labels == 1).sum())
    distinct = int(np.unique(gains_all[labels == 1]).size)
    log(
        f"  {positives:,} positives with {distinct:,} distinct read levels; "
        f"gain range {gains_all[labels == 1].min():.2f} to "
        f"{gains_all[labels == 1].max():.2f}"
    )
    pairs = positives * (positives - 1) // 2
    log(f"  graded supervision adds up to {pairs:,} positive-positive orderings")

    model = model.to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=learning_rate)
    best_score, best_state = -np.inf, {
        k: v.detach().clone() for k, v in model.state_dict().items()
    }
    running = 0.0
    for step, index in enumerate(
        stratified_batches(labels, n_pos, n_neg, rng, steps), 1
    ):
        model.train()
        x = torch.from_numpy(to_channels(guides[index], targets[index])).to(device)
        g = torch.from_numpy(gains_all[index].astype(np.float32)).to(device)
        optimiser.zero_grad()
        loss = graded_ranking_loss(model(x), g, hard_negatives)
        loss.backward()
        optimiser.step()
        running += float(loss.detach())

        if step % eval_every == 0 or step == steps:
            message = f"  step {step}/{steps}  loss {running / eval_every:.5f}"
            running = 0.0
            if validation is not None:
                v_guides, v_targets, v_labels = validation
                score = _selection_score(
                    v_labels,
                    predict(model, v_guides, v_targets, device),
                    validation_guides,
                )
                message += f"  val AUPR {score:.4f}"
                if score > best_score:
                    best_score = score
                    best_state = {
                        k: v.detach().clone() for k, v in model.state_dict().items()
                    }
                    message += "  *"
            log(message)

    if validation is not None:
        model.load_state_dict(best_state)
        log(f"  restored best step, val AUPR {best_score:.4f}")
    return model, best_score
