"""Leaderboard estimator: final score = 0.70 * coverage + 0.30 * macro-F1 (private test split).

Three independent views of the macro-F1 on test.csv, then a combined estimate:

  A. CV bootstrap      resample the blend's out-of-fold rows to the size of the public /
                       private split -> spread of macro-F1 from sampling noise alone.
  B. Calibrated self-estimate on test.csv itself
                       temperature-calibrate the blend on OOF, then draw test labels from the
                       calibrated probabilities and score our fixed argmax predictions. This
                       reflects how hard *this* test set is for the model (confident = easy).
                       Validated by running the same procedure on OOF (must match real OOF F1).
  C. Public-LB update  the observed public score is a noisy measurement of the same model on
                       part of test.csv. Shrink it toward the prior (A/B) by its sampling
                       noise; private is then predicted from the shared "test is easier/harder"
                       shift plus its own sampling noise.

Coverage is projected to the deadline from the crawl's recent rate.

Usage:
  python -m model.lb_estimate data/artifacts/<blend> --public-lb 0.85 --public-frac 0.3 \
      --deadline 2026-12-05T23:59
"""

from __future__ import annotations

import argparse
import sqlite3
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from model.artifacts import PCOLS
from model.cv import macro_f1
from model.data import CLASSES

TOTAL = 4449  # archive's training-review count (coverage denominator)
RNG = np.random.default_rng(0)


def f1_fast(y: np.ndarray, p: np.ndarray, k: int = 3) -> float:
    s = 0.0
    for c in range(k):
        tp = np.sum((y == c) & (p == c))
        fp = np.sum((y != c) & (p == c))
        fn = np.sum((y == c) & (p != c))
        s += 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    return s / k


def temperature(logp: np.ndarray, y: np.ndarray) -> float:
    def nll(t):
        z = logp / t
        z = z - z.max(1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        return -lp[np.arange(len(y)), y].mean()
    return minimize_scalar(nll, bounds=(0.2, 5.0), method="bounded").x


def calibrate(p: np.ndarray, t: float) -> np.ndarray:
    z = np.log(np.clip(p, 1e-9, 1)) / t
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def self_estimate(pc: np.ndarray, pred: np.ndarray, idx_sets, n_sim=4000) -> list[np.ndarray]:
    """Draw labels from calibrated probs; score fixed preds on each index subset."""
    cum = pc.cumsum(1)
    out = [np.empty(n_sim) for _ in idx_sets]
    for s in range(n_sim):
        y = (RNG.random((len(pc), 1)) > cum).sum(1)
        for j, idx in enumerate(idx_sets):
            out[j][s] = f1_fast(y[idx], pred[idx])
    return out


def q(x):
    return f"{np.mean(x):.4f}  (90% {np.quantile(x, .05):.4f}-{np.quantile(x, .95):.4f})"


def coverage_projection(db: str, deadline: str | None, hours: float = 3.0):
    with sqlite3.connect(db) as c:
        n = c.execute("select count(*) from reviews").fetchone()[0]
        last = c.execute("select max(first_seen) from reviews").fetchone()[0]
        t_last = datetime.fromisoformat(last)
        since = (t_last - timedelta(hours=hours)).isoformat()
        rate = c.execute("select count(*) from reviews where first_seen >= ?",
                         (since,)).fetchone()[0] / hours
    cov_now = n / TOTAL
    if not deadline:
        return cov_now, cov_now, rate, None
    dl = datetime.fromisoformat(deadline)
    dl = dl.replace(tzinfo=datetime.now().astimezone().tzinfo) if dl.tzinfo is None else dl
    h_left = max(0.0, (dl - datetime.now(UTC)).total_seconds() / 3600)
    return cov_now, min(1.0, (n + rate * h_left) / TOTAL), rate, h_left


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("blend")
    ap.add_argument("--public-lb", type=float, default=None, help="observed public macro-F1")
    ap.add_argument("--public-frac", type=float, default=0.3,
                    help="share of test.csv scored on the public LB (Kaggle default-ish 0.3)")
    ap.add_argument("--coverage", type=float, default=None, help="override coverage (0-1)")
    ap.add_argument("--deadline", default=None, help="local ISO time, e.g. 2026-12-05T23:59")
    ap.add_argument("--db", default="data/heist.db")
    a = ap.parse_args()

    oof = pd.read_parquet(f"{a.blend}/oof.parquet")
    test = pd.read_parquet(f"{a.blend}/test_probs.parquet")
    y = oof["label"].map(CLASSES.index).to_numpy()
    po, pt = oof[PCOLS].to_numpy(), test[PCOLS].to_numpy()
    pred_o, pred_t = po.argmax(1), pt.argmax(1)
    n_test = len(test)
    n_pub = round(n_test * a.public_frac)
    n_priv = n_test - n_pub
    oof_f1 = macro_f1(oof["label"], np.array(CLASSES)[pred_o])

    # A. CV bootstrap
    bs = {k: np.array([f1_fast(y[i], pred_o[i]) for i in
                       (RNG.integers(0, len(y), n) for _ in range(4000))])
          for k, n in (("public", n_pub), ("private", n_priv), ("full", n_test))}

    # B. calibrated self-estimate (validated on OOF first)
    t = temperature(np.log(np.clip(po, 1e-9, 1)), y)
    pc_o, pc_t = calibrate(po, t), calibrate(pt, t)
    (val,) = self_estimate(pc_o, pred_o, [np.arange(len(y))], 1000)
    perm = RNG.permutation(n_test)
    full_b, pub_b, priv_b = self_estimate(pc_t, pred_t,
                                          [np.arange(n_test), perm[:n_pub], perm[n_pub:]])
    # the self-estimate is optimistic even on OOF (where truth is known): remove that bias
    bias = np.mean(val) - oof_f1
    full_b, pub_b, priv_b = full_b - bias, pub_b - bias, priv_b - bias

    print(f"blend: {a.blend}")
    print(f"test rows {n_test}  public {n_pub}  private {n_priv}  (public share {a.public_frac})")
    print(f"pred mix test {np.bincount(pred_t, minlength=3) / n_test}  "
          f"oof label mix {np.bincount(y, minlength=3) / len(y)}")
    print("\nA. CV bootstrap (OOF macro-F1 %.4f)" % oof_f1)
    for k in ("public", "private"):
        print(f"   {k:8s} {q(bs[k])}")
    print(f"\nB. calibrated self-estimate (temperature {t:.2f})")
    print(f"   check on OOF: estimated {np.mean(val):.4f} vs real {oof_f1:.4f} "
          f"-> bias {bias:+.4f} removed below")
    print(f"   full test {q(full_b)}")
    print(f"   public    {q(pub_b)}\n   private   {q(priv_b)}")

    # prior for the model's true test F1: average of A and B, prior spread = their gap + CV std
    mu0 = (oof_f1 + np.mean(full_b)) / 2
    tau = max(0.015, abs(oof_f1 - np.mean(full_b)))      # uncertainty in test difficulty
    sd_pub = np.std(bs["public"])                        # sampling noise of the public split
    sd_priv = np.std(bs["private"])
    if a.public_lb is not None:
        w = tau**2 / (tau**2 + sd_pub**2)
        mu = mu0 + w * (a.public_lb - mu0)
        sd_mu = np.sqrt(w) * sd_pub
        print(f"\nC. public-LB update: observed {a.public_lb:.4f}, prior {mu0:.4f} +- {tau:.4f}, "
              f"public noise +- {sd_pub:.4f} -> weight {w:.2f}")
    else:
        mu, sd_mu = mu0, tau
        print(f"\nC. no public score given: prior {mu0:.4f} +- {tau:.4f}")
    sd = np.sqrt(sd_mu**2 + sd_priv**2)
    print(f"   expected PRIVATE macro-F1 {mu:.4f}  (90% {mu - 1.645 * sd:.4f}-{mu + 1.645 * sd:.4f})")

    cov_now, cov_dl, rate, h_left = coverage_projection(a.db, a.deadline)
    if a.coverage is not None:
        cov_now = cov_dl = a.coverage
    print(f"\ncoverage now {cov_now:.4f}" + (f"; crawl rate {rate:.1f}/h, {h_left:.1f} h left -> "
                                             f"projected {cov_dl:.4f} at deadline" if h_left is not None else ""))
    for label, c in (("now", cov_now), ("at deadline", cov_dl)) if h_left is not None else (("now", cov_now),):
        s = 0.7 * c + 0.3 * mu
        print(f"FINAL SCORE ({label}): {s:.4f}  (90% {0.7 * c + 0.3 * (mu - 1.645 * sd):.4f}-"
              f"{0.7 * c + 0.3 * (mu + 1.645 * sd):.4f})  = 0.7*{c:.4f} + 0.3*{mu:.4f}")


if __name__ == "__main__":
    main()
