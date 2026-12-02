"""Fit evaluation functions to observed moves and compare them.

Every evaluator defines a softmax choice model over the m*n possible moves,

    P(move a | board) = exp(theta . phi(a)) / sum_a' exp(theta . phi(a'))

which is a conditional (multinomial) logit: the log-likelihood is concave in
theta, so maximum likelihood is a small, well-behaved optimisation. The
proposal's question "which evaluation maximises prod_t p(s_{t+1} | E, s_t)" is
answered by comparing these likelihoods, on held-out participants so that
evaluators with more free weights get no unfair advantage.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import digamma, gammaln

from .decisions import DecisionSet
from .evaluators import Evaluator


@dataclass
class FitResult:
    model: str
    features: tuple
    theta: np.ndarray  # weights on the raw feature scale
    ll: float  # log-likelihood (no penalty) of the decisions it was fit to
    n: int  # number of decisions
    converged: bool = True
    lapse: float = 0.0  # probability of a uniformly random move (0 unless fit with lapse=True)
    has_lapse: bool = False

    @property
    def k(self) -> int:
        return len(self.features) + int(self.has_lapse)

    @property
    def aic(self) -> float:
        return 2 * self.k - 2 * self.ll

    @property
    def bic(self) -> float:
        return self.k * np.log(max(self.n, 1)) - 2 * self.ll


def _usable(block, cols, subset=None) -> np.ndarray:
    """Move decisions whose features for this model are all known."""
    mask = block.is_move.copy()
    if subset is not None:
        mask &= subset
    if cols:
        mask &= np.isfinite(block.X[:, :, cols]).all(axis=(1, 2))
    return mask


def _design(dset: DecisionSet, ev: Evaluator, subsets=None):
    cols = [dset.col(f) for f in ev.features]
    out = []
    for b, block in enumerate(dset.blocks):
        mask = _usable(block, cols, None if subsets is None else subsets[b])
        x = block.X[mask][:, :, cols].astype(np.float64)
        out.append((x, block.chosen[mask], mask))
    return out


def _loglik_terms(x: np.ndarray, y: np.ndarray, theta: np.ndarray, lapse: float = 0.0):
    """Per-decision log-likelihood, softmax probabilities and tie-aware top-1 credit.

    With a lapse rate eps the choice rule is  (1 - eps) * softmax + eps * uniform.
    """
    if x.shape[0] == 0:
        return np.zeros(0), np.zeros((0, x.shape[1])), np.zeros(0)
    z = x @ theta if x.shape[2] else np.zeros(x.shape[:2])
    zmax = z.max(1, keepdims=True)
    ez = np.exp(z - zmax)
    denom = ez.sum(1, keepdims=True)
    p = ez / denom
    idx = np.arange(len(y))
    if lapse > 0:
        ll = np.log((1 - lapse) * p[idx, y] + lapse / x.shape[1])
    else:
        ll = z[idx, y] - zmax[:, 0] - np.log(denom[:, 0])
    is_top = z >= zmax - 1e-9
    top1 = is_top[idx, y] / is_top.sum(1)
    return ll, p, top1


def fit(dset: DecisionSet, ev: Evaluator, subsets=None, l2: float = 0.02, lapse: bool = False) -> FitResult:
    """Weights that maximise the likelihood of the observed moves.

    l2 is a weak Gaussian prior (0.02 = standard deviation 5 on standardised
    features). With thousands of moves it changes nothing measurable; it only
    keeps a weight finite when the data cannot pin it down at all, e.g. when
    nobody in the training data ever makes a move the evaluator hates.

    It does NOT make the plain softmax robust: a weight learned from people who
    avoid violations can still make one held-out move that creates a hundred
    of them cost hundreds of nats. That is what lapse=True and the
    per-participant median in the comparison table are for.

    lapse=True also estimates a lapse rate: the probability that a move is
    made uniformly at random instead of by the softmax. It protects sharp
    evaluators from being flattened by a handful of moves they consider
    disastrous.
    """
    data = _design(dset, ev, subsets)
    n = int(sum(len(y) for _, y, _ in data))
    if ev.n_params == 0:
        ll = -sum(len(y) * np.log(x.shape[1]) for x, y, _ in data)
        return FitResult(ev.name, ev.features, np.zeros(0), float(ll), n)
    if n == 0:
        return FitResult(ev.name, ev.features, np.zeros(ev.n_params), 0.0, 0, converged=False, has_lapse=lapse)

    # put features on a common scale so the optimiser is well conditioned
    flat = np.concatenate([x.reshape(-1, x.shape[2]) for x, _, _ in data if len(x)])
    scale = flat.std(0)
    scale[scale < 1e-9] = 1.0
    scaled = [(x / scale, y) for x, y, _ in data if len(y)]
    k = ev.n_params

    def objective(theta):
        total, grad = 0.0, np.zeros_like(theta)
        for x, y in scaled:
            ll, p, _ = _loglik_terms(x, y, theta)
            total += ll.sum()
            grad += x[np.arange(len(y)), y].sum(0) - np.einsum("da,dak->k", p, x)
        return -total + l2 * theta @ theta, -grad + 2 * l2 * theta

    res = minimize(objective, np.zeros(k), jac=True, method="L-BFGS-B", bounds=list(ev.bounds))
    if not lapse:
        ll = sum(_loglik_terms(x, y, res.x)[0].sum() for x, y in scaled)
        return FitResult(ev.name, ev.features, res.x / scale, float(ll), n, converged=bool(res.success))

    def objective_lapse(params):
        theta, eta = params[:k], params[k]
        eps = 1.0 / (1.0 + np.exp(-eta))
        total, grad = 0.0, np.zeros(k + 1)
        for x, y in scaled:
            idx = np.arange(len(y))
            _, p, _ = _loglik_terms(x, y, theta)
            soft = p[idx, y]
            lik = (1 - eps) * soft + eps / x.shape[1]
            total += np.log(lik).sum()
            resp = (1 - eps) * soft / lik  # how much of each choice the softmax explains
            grad[:k] += (resp[:, None] * x[idx, y]).sum(0) - np.einsum("d,da,dak->k", resp, p, x)
            grad[k] += ((1.0 / x.shape[1] - soft) / lik).sum() * eps * (1 - eps)
        return -total + l2 * theta @ theta, -grad + 2 * l2 * np.append(theta, 0.0)

    bounds = list(ev.bounds) + [(-12.0, 3.0)]
    best = None
    for start in (np.append(res.x, -4.0), np.append(np.zeros(k), -2.0), np.append(3 * res.x, -2.0)):
        cand = minimize(objective_lapse, start, jac=True, method="L-BFGS-B", bounds=bounds)
        if best is None or cand.fun < best.fun:
            best = cand
    theta, eps = best.x[:k], float(1.0 / (1.0 + np.exp(-best.x[k])))
    ll = sum(_loglik_terms(x, y, theta, eps)[0].sum() for x, y in scaled)
    return FitResult(ev.name, ev.features, theta / scale, float(ll), n, converged=bool(best.success),
                     lapse=eps, has_lapse=True)


def predict(dset: DecisionSet, ev: Evaluator, theta, subsets=None, lapse: float = 0.0):
    """Per-block arrays (NaN where the model does not apply) of the log-likelihood
    of each observed move and its tie-aware top-1 credit."""
    lls, tops = [], []
    for (x, y, mask), block in zip(_design(dset, ev, subsets), dset.blocks):
        ll = np.full(len(block.chosen), np.nan)
        top = np.full(len(block.chosen), np.nan)
        ll[mask], _, top[mask] = _loglik_terms(x, y, np.asarray(theta, dtype=float), lapse)
        lls.append(ll)
        tops.append(top)
    return lls, tops


def _and(masks, subsets):
    return masks if subsets is None else [a & b for a, b in zip(masks, subsets)]


def fold_plan(dset: DecisionSet, n_folds: int, seed: int, subsets=None):
    """Assign folds to the participants who actually have analysed moves.

    Returns (fold index per participant id, -1 for participants with nothing to
    analyse; number of folds, 0 if cross-validation is impossible).
    """
    active = np.zeros(dset.n_participants, dtype=bool)
    for b, block in enumerate(dset.blocks):
        mask = block.is_move if subsets is None else (block.is_move & subsets[b])
        active[block.pid[mask]] = True
    ids = np.flatnonzero(active)
    folds = np.full(dset.n_participants, -1, dtype=np.int64)
    k = min(int(n_folds), len(ids))
    if k < 2:
        return folds, 0
    folds[ids] = make_folds(len(ids), k, seed)
    return folds, k


def make_folds(n_participants: int, n_folds: int, seed: int) -> np.ndarray:
    """Fold index for each of n_participants (balanced, shuffled)."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_participants)
    folds = np.empty(n_participants, dtype=np.int64)
    folds[order] = np.arange(n_participants) % max(1, min(n_folds, n_participants))
    return folds


def cross_validate(dset: DecisionSet, evaluators, n_folds: int = 5, seed: int = 0, subsets=None,
                   l2: float = 0.02, lapse: bool = False):
    """Leave-participants-out cross-validation.

    Returns {model: {"ll": [per-block arrays], "top1": [per-block arrays]}}: for
    every observed move, its log-likelihood under weights fit WITHOUT that
    participant's data. With fewer than 2 participants (or n_folds < 2) nothing
    can be held out and the values are in-sample; fold_plan() tells the caller.
    """
    folds, n_folds_eff = fold_plan(dset, n_folds, seed, subsets)
    out = {}
    for ev in evaluators:
        ll = [np.full(len(b.chosen), np.nan) for b in dset.blocks]
        top = [np.full(len(b.chosen), np.nan) for b in dset.blocks]
        if n_folds_eff < 2:
            res = fit(dset, ev, subsets, l2, lapse)
            ll, top = predict(dset, ev, res.theta, subsets, res.lapse)
        else:
            for f in range(n_folds_eff):
                in_test = [folds[b.pid] == f for b in dset.blocks]
                train = _and([~t for t in in_test], subsets)
                test = _and(in_test, subsets)
                res = fit(dset, ev, train, l2, lapse)
                ll_f, top_f = predict(dset, ev, res.theta, test, res.lapse)
                for b in range(len(dset.blocks)):
                    done = np.isfinite(ll_f[b])
                    ll[b][done], top[b][done] = ll_f[b][done], top_f[b][done]
        out[ev.name] = {"ll": ll, "top1": top}
    return out


def fit_participants(dset: DecisionSet, evaluators, l2: float = 0.02, subsets=None, lapse: bool = False):
    """Fit every evaluator separately to every participant.

    Uses the same weak prior as the pooled fits. Returns a list of dict rows.
    lapse=True also fits each one with a share of random clicks (bic_lapse, lapse_rate).
    """
    rows = []
    for pid in range(dset.n_participants):
        mine = _and([b.pid == pid for b in dset.blocks], subsets)
        for ev in evaluators:
            res = fit(dset, ev, mine, l2)
            row = {
                "pid": pid, "model": ev.name, "n": res.n, "k": res.k, "ll": res.ll,
                "aic": res.aic, "bic": res.bic,
                **{f"w_{f}": w for f, w in zip(ev.features, res.theta)},
            }
            if lapse:
                alt = fit(dset, ev, mine, l2, lapse=True)
                row.update({"ll_lapse": alt.ll, "bic_lapse": alt.bic, "lapse_rate": alt.lapse if ev.n_params else np.nan})
            rows.append(row)
    return rows


# --------------------------------------------------------------------------
# random-effects Bayesian model selection (Stephan et al. 2009; Rigoux et al. 2014)
# --------------------------------------------------------------------------
def bms(log_evidence: np.ndarray, n_samples: int = 200_000, seed: int = 0) -> dict:
    """Group-level model selection treating "which model a participant uses" as a
    random effect.

    log_evidence  (N participants, K models) log model evidence, here -BIC/2.
    Returns expected model frequencies, exceedance probabilities (probability
    that a model is the most frequent in the population), the Bayesian omnibus
    risk (probability that frequencies are in fact all equal) and protected
    exceedance probabilities.
    """
    lme = np.asarray(log_evidence, dtype=float)
    n, k = lme.shape
    alpha0 = np.ones(k)
    alpha = alpha0.copy()
    g = np.full((n, k), 1.0 / k)
    for _ in range(1000):
        log_u = lme + digamma(alpha) - digamma(alpha.sum())
        log_u -= log_u.max(1, keepdims=True)
        g = np.exp(log_u)
        g /= g.sum(1, keepdims=True)
        new = alpha0 + g.sum(0)
        if np.abs(new - alpha).max() < 1e-8:
            alpha = new
            break
        alpha = new

    rng = np.random.default_rng(seed)
    samples = rng.dirichlet(alpha, size=n_samples)
    xp = np.bincount(samples.argmax(1), minlength=k) / n_samples

    # free energy of the random-effects model ...
    e_log_r = digamma(alpha) - digamma(alpha.sum())
    f1 = (
        (g * (lme + e_log_r)).sum()
        + gammaln(alpha0.sum()) - gammaln(alpha0).sum() + ((alpha0 - 1) * e_log_r).sum()
        + gammaln(alpha).sum() - gammaln(alpha.sum()) - ((alpha - 1) * e_log_r).sum()
        - (g * np.log(g + 1e-300)).sum()
    )
    # ... and of the null model in which all models are equally frequent
    mx = lme.max(1, keepdims=True)
    f0 = (mx[:, 0] + np.log(np.exp(lme - mx).mean(1))).sum()
    bor = 1.0 / (1.0 + np.exp(np.clip(f1 - f0, -700, 700)))
    pxp = xp * (1 - bor) + bor / k
    return {"alpha": alpha, "frequency": alpha / alpha.sum(), "xp": xp, "bor": float(bor), "pxp": pxp,
            "assignment": g}
