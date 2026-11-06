"""A learned position-specific substitution model, as a third ensemble family.

Why a third family at all. Rank-averaging the trees and the CNN gained 0.0635
on the benchmark, and the measured Spearman between them is only 0.208. For N
exchangeable scores with pairwise correlation rho, Var(mean) decays as
sigma^2 (1/N + (N-1) rho / N), approaching sigma^2 rho. At rho = 0.208 the
floor is sqrt(0.208) = 0.456 of single-model SD, while N = 2 only reaches
0.777. So two models capture 41% of the available variance reduction and the
rest needs a third family whose errors are decorrelated from both, not a
better version of either.

Why this family. CFD scores a site by multiplying one hand-fitted penalty per
mismatch, each indexed by position and substitution identity. That is a linear
model in log space with coefficients fitted once, in 2016, on a different
assay. This module fits the same functional form to the measured data: one
weight per (position, guide base, target base) triple, 864 in all, trained by
logistic regression. Nothing is shared with the trees' 49 engineered features
or the CNN's convolution except the underlying alignment, and the inductive
bias is additive rather than interaction-driven, which is where the
decorrelation comes from.

It is deliberately weak on its own. A purely additive model cannot express
that two adjacent mismatches are worse than two distant ones, which both other
families can. Being wrong in a different direction is the point.
"""

from __future__ import annotations

import numpy as np

from .deep import N_SYMBOLS, WINDOW

N_FEATURES = WINDOW * N_SYMBOLS * N_SYMBOLS  # 24 positions x 6 x 6 = 864


def design_matrix(guides: np.ndarray, targets: np.ndarray):
    """Sparse one-hot over (position, guide symbol, target symbol).

    Exactly one feature fires per position, so every row has WINDOW nonzeros
    regardless of how many mismatches it carries. Dense would be 864 floats
    per row, which at 1.4M rows is 4.8GB; sparse is 24 indices.
    """
    from scipy import sparse

    n = guides.shape[0]
    positions = np.arange(WINDOW, dtype=np.int64)[None, :]
    columns = (
        positions * (N_SYMBOLS * N_SYMBOLS)
        + guides.astype(np.int64) * N_SYMBOLS
        + targets.astype(np.int64)
    ).ravel()
    indptr = np.arange(0, n * WINDOW + 1, WINDOW, dtype=np.int64)
    data = np.ones(n * WINDOW, dtype=np.float32)
    return sparse.csr_matrix((data, columns, indptr), shape=(n, N_FEATURES))


def fit(x, y, *, max_iter: int = 30, C: float = 1.0, seed: int = 0, log=print):
    """Logistic regression with balanced class weights.

    Balanced weighting rather than a tuned threshold because the output is
    consumed as a ranking: only the order matters, and AUPR is invariant to
    any monotone transform of the scores.
    """
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression(
        penalty="l2",
        C=C,
        class_weight="balanced",
        solver="liblinear",
        max_iter=max_iter,
        random_state=seed,
    )
    model.fit(x, y)
    log(f"  fitted {N_FEATURES} coefficients on {x.shape[0]:,} rows")
    return model


def score(model, x) -> np.ndarray:
    """Decision values, not probabilities: a monotone transform is free."""
    return model.decision_function(x).astype(np.float64)


def substitution_table(model) -> np.ndarray:
    """Coefficients reshaped to (position, guide symbol, target symbol).

    Readable as a learned analogue of the CFD mismatch table, which makes the
    model auditable in the same way the hand-written scorer is.
    """
    return model.coef_.reshape(WINDOW, N_SYMBOLS, N_SYMBOLS)
