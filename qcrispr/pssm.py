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
families can. Being wrong in a different direction was the point.

MEASURED OUTCOME, recorded here because it refutes the reasoning above. The
family is weak as expected, 0.3342 against 0.4642 for the trees and 0.5006 for
the CNN, and nearly blind to bulges at 0.0404 since a gap shifts every
downstream position. But it is NOT decorrelated from the CNN: Spearman 0.4906,
against 0.1707 between the trees and the CNN. So the dominant learnable signal
here is additive position-specific substitution, which a convolution largely
rediscovers, and the CNN's advantage over CFD is better-fitted additive weights
rather than interaction modelling.

Adding it to the two-family ensemble therefore dilutes: 0.5148 against 0.5360.
Equal-weight averaging assumes exchangeable components of comparable variance,
which a 0.33 model and a 0.50 model are not. Kept in the repository as a
measured negative result and as the learned analogue of CFD, not as part of the
recommended configuration.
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

    # No explicit penalty: it is deprecated in sklearn 1.8 in favour of
    # l1_ratio, and l1_ratio=0 is the L2 default this wants anyway.
    model = LogisticRegression(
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
