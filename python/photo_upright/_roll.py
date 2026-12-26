"""A roll of film, or any pictures taken in order: neighbors settle the ones that are nearly sure."""

from __future__ import annotations

import math
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np

from photo_upright._predict import MAX_DISAGREEMENT, OrientPrediction, decide

# Leave-one-out 4-state Sticky-HMM parameters for strip-ordered roll batches:
# tracks physical 6-frame strip flips (e.g. strips 1-2 right-way-up, strip 3 upside-down)
# while preserving lone confident portrait shots.
_HMM_MIN_CONFIDENT = 4
_HMM_HIGH_CONF = 0.76
_HMM_STAY_PROB = 0.90
_HMM_MAX_STATE_ENTROPY = 0.76
_HMM_TEMPER = 0.45
# Emission matrix E[strip_dir, frame_abs_rot]: dominant strip axis (0.76), +-90 deg camera turn (0.11 each), 180 deg opposite (0.02).
_HMM_BASE_EMISSION = np.array(
    [
        [0.76, 0.11, 0.02, 0.11],
        [0.11, 0.76, 0.11, 0.02],
        [0.02, 0.11, 0.76, 0.11],
        [0.11, 0.02, 0.11, 0.76],
    ],
    dtype=np.float64,
)


def smooth_roll(
    predictions: Iterable[OrientPrediction],
    rotations: Optional[Sequence[int]] = None,
    mirrors: Optional[Sequence[Tuple[bool, bool]]] = None,
) -> list[OrientPrediction]:
    """Settles the predictions that are nearly sure from their neighbors, in scan order.

    Strips of film go into a scanner either way round, so upside-down frames come in runs. A leave-one-out
    4-state Sticky-HMM follows the runs, and leaves a confident lone portrait and blank frames as they are.
    *rotations* are the quarter turns counter-clockwise each picture already had when it was predicted, and
    *mirrors* its mirrors: only frames with the same mirrors are compared.
    """
    predictions = list(predictions)
    n = len(predictions)
    for name, given in (("rotations", rotations), ("mirrors", mirrors)):
        if given is not None and len(given) != n:
            raise ValueError(f"{len(given)} {name} for {n} predictions")
    if n < _HMM_MIN_CONFIDENT:
        return predictions

    rots = [0] * n if rotations is None else [int(r) % 4 for r in rotations]
    flips = [(False, False)] * n if mirrors is None else list(mirrors)

    buckets: dict[Tuple[bool, bool], list[int]] = {}
    for idx, fk in enumerate(flips):
        buckets.setdefault(fk, []).append(idx)

    out = list(predictions)
    for indices in buckets.values():
        m = len(indices)
        if m < _HMM_MIN_CONFIDENT:
            continue

        abs_probs = np.zeros((m, 4), dtype=np.float64)
        informative = np.zeros(m, dtype=bool)
        n_high = 0
        for k_pos, idx in enumerate(indices):
            pred = predictions[idx]
            p = np.asarray(pred.probs, dtype=np.float64)
            is_blank = pred.margin == 0.0 and np.allclose(p, 0.25, atol=1e-4)
            if is_blank:
                abs_probs[k_pos] = 0.25
                continue
            base_r = rots[idx]
            for u in range(4):
                abs_probs[k_pos, (base_r + u) % 4] = p[u]
            if pred.disagreement <= MAX_DISAGREEMENT:
                informative[k_pos] = True
                if float(p.max()) >= _HMM_HIGH_CONF:
                    n_high += 1

        if n_high < _HMM_MIN_CONFIDENT:
            continue

        prior_abs, loo_state = _sticky_hmm_leave_one_out_priors(abs_probs, informative)
        for k_pos, idx in enumerate(indices):
            pred = predictions[idx]
            p = np.asarray(pred.probs, dtype=np.float64)
            if pred.margin == 0.0 and np.allclose(p, 0.25, atol=1e-4):
                continue
            st = loo_state[k_pos]
            norm_ent = -float(np.sum(st * np.log(np.clip(st, 1e-12, 1.0)))) / math.log(4.0)
            if norm_ent > _HMM_MAX_STATE_ENTROPY:
                continue
            base_r = rots[idx]
            tempered_u = np.array([prior_abs[k_pos, (base_r + u) % 4] ** _HMM_TEMPER for u in range(4)], dtype=np.float64)
            post = p * tempered_u
            total = float(post.sum())
            if total > 0.0:
                out[idx] = decide((post / total).astype(np.float32), pred.disagreement)
    return out


def _sticky_hmm_leave_one_out_priors(abs_probs: np.ndarray, informative: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Run exact log-space Forward-Backward on a 4-state Sticky-HMM over scan-ordered frames,
    returning `(N, 4)` leave-one-out predictive state marginals `P(d_t | frames != t)`."""
    n = abs_probs.shape[0]
    stay = _HMM_STAY_PROB
    switch = (1.0 - stay) / 3.0
    trans = np.full((4, 4), switch, dtype=np.float64)
    np.fill_diagonal(trans, stay)

    # Adapt portrait +-90 deg emission asymmetry slightly if the roll has a clear shutter-grip hand preference.
    emiss = _HMM_BASE_EMISSION.copy()
    high_mask = informative & (abs_probs.max(axis=1) >= _HMM_HIGH_CONF)
    if int(high_mask.sum()) >= _HMM_MIN_CONFIDENT:
        grip_counts = abs_probs[high_mask].sum(axis=0)
        p13 = grip_counts[1] + grip_counts[3]
        if p13 > 1.5:
            w1 = float(np.clip((grip_counts[1] + 0.5) / (p13 + 1.0), 0.20, 0.80))
            emiss[0, 1], emiss[0, 3] = 0.22 * w1, 0.22 * (1.0 - w1)
            emiss[2, 3], emiss[2, 1] = 0.22 * w1, 0.22 * (1.0 - w1)

    # Per-frame state likelihood L[t, d] = sum_a E[d, a] * abs_probs[t, a] (uniform 1.0 when uninformative).
    obs_lik = np.ones((n, 4), dtype=np.float64)
    for t in range(n):
        if informative[t]:
            obs_lik[t] = np.clip(emiss @ abs_probs[t], 1e-6, 1.0)

    # Forward predictive alpha_pred[t] = P(d_t | y_{0..t-1})
    alpha_pred = np.zeros((n, 4), dtype=np.float64)
    cur = np.full(4, 0.25, dtype=np.float64)
    for t in range(n):
        alpha_pred[t] = cur
        post = cur * obs_lik[t]
        post /= max(1e-12, float(post.sum()))
        cur = trans.T @ post

    # Backward predictive beta_pred[t] = P(y_{t+1..n-1} | d_t) (rescaled at each step)
    beta_pred = np.ones((n, 4), dtype=np.float64)
    nxt = np.ones(4, dtype=np.float64)
    for t in range(n - 1, -1, -1):
        beta_pred[t] = nxt
        msg = obs_lik[t] * nxt
        nxt = trans @ msg
        nxt /= max(1e-12, float(nxt.sum()))

    loo_state = alpha_pred * beta_pred
    loo_state /= np.maximum(1e-12, loo_state.sum(axis=1, keepdims=True))
    # Map strip state marginal P(d_t | y_{-t}) through emission matrix to frame orientation prior P(a_t | y_{-t}).
    return loo_state @ emiss, loo_state
