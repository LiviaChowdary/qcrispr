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

    if stats is not None:
        stats["row_keys"] = np.asarray(keys, dtype=np.uint64)
        stats["guides"] = len(guide_index)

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
            score = average_precision(v_labels, scores)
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


def stratified_batches(labels: np.ndarray, n_pos: int, n_neg: int, rng, steps: int):
    """Yield index arrays holding exactly n_pos positives and n_neg negatives.

    Uniform sampling at this imbalance wastes most steps. Fixing the per-batch
    composition makes every step carry positive signal, which changes the
    effective sample size of the whole run rather than the architecture.

    Positives are drawn with replacement because there are only a few thousand
    of them and a pass that used each once would be over in two steps.
    """
    pos_index = np.flatnonzero(labels == 1)
    neg_index = np.flatnonzero(labels == 0)
    for _ in range(steps):
        yield np.concatenate(
            [
                rng.choice(pos_index, size=n_pos, replace=True),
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
    eval_every: int = 100,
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
    for step, index in enumerate(
        stratified_batches(labels, n_pos, n_neg, rng, steps), 1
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
                score = average_precision(
                    v_labels, predict(model, v_guides, v_targets, device)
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
        # Bump when the stored payload changes shape. Caches written before
        # row keys existed contain no keys, and serving one would hand the
        # caller silently empty identities rather than an error.
        "v2",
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
                stats["row_keys"] = stored["row_keys"]
                stats["guides"] = int(stored["n_guides"])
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
            row_keys=own_stats["row_keys"],
            n_guides=np.array(own_stats["guides"]),
        )
        log(f"  wrote cache {cache.name}")
    return result
