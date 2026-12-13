"""Monte Carlo analysis via circular block bootstrap of strategy returns.

Resampling contiguous blocks (instead of single days) preserves short-term
autocorrelation and volatility clustering. Block starts are uniform over
ALL positions and blocks wrap around the end of the series (circular
bootstrap, Politis & Romano 1992): with starts restricted to
[0, n - block_size] the last bars would be underrepresented, because they
can only appear near the end of a block. The result answers: "if the same
kind of returns had arrived in a different order, how bad/good could the
outcome plausibly have been?" It does NOT predict future returns.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class MonteCarloResult:
    n_sims: int
    final_equity_percentiles: dict[int, float]
    max_drawdown_percentiles: dict[int, float]  # fractions, e.g. 0.4 = -40%
    prob_loss: float          # P(final equity < initial)
    prob_ruin: float          # P(drawdown worse than ruin_threshold)
    ruin_threshold: float


def block_bootstrap(returns: pd.Series | np.ndarray, initial_balance: float = 10_000.0,
                    n_sims: int = 2_000, block_size: int = 20, seed: int = 42,
                    ruin_threshold: float = 0.5) -> MonteCarloResult:
    """Circular block-bootstrap `returns` (per-bar simple returns).

    Every bar is an equally likely block start; blocks that run past the
    end wrap to the beginning, so the last bars are represented exactly
    as often as any others.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < block_size * 2:
        raise ValueError("not enough returns for block bootstrap")
    rng = np.random.default_rng(seed)
    n = len(r)
    n_blocks = int(np.ceil(n / block_size))
    starts = rng.integers(0, n, size=(n_sims, n_blocks))
    idx = ((starts[:, :, None] + np.arange(block_size)[None, None, :]) % n).reshape(n_sims, -1)[:, :n]
    paths = initial_balance * np.cumprod(1 + r[idx], axis=1)
    peaks = np.maximum.accumulate(
        np.hstack([np.full((n_sims, 1), initial_balance), paths]), axis=1)
    drawdowns = ((peaks[:, 1:] - paths) / peaks[:, 1:]).max(axis=1)
    finals = paths[:, -1]
    pct = [5, 25, 50, 75, 95]
    return MonteCarloResult(
        n_sims=n_sims,
        final_equity_percentiles={p: float(np.percentile(finals, p)) for p in pct},
        max_drawdown_percentiles={p: float(np.percentile(drawdowns, p)) for p in pct},
        prob_loss=float((finals < initial_balance).mean()),
        prob_ruin=float((drawdowns > ruin_threshold).mean()),
        ruin_threshold=ruin_threshold,
    )


def format_monte_carlo(mc: MonteCarloResult, initial_balance: float,
                       label: str | None = None) -> str:
    """Format MC results; `label` names the return source, e.g.
    "in-sample" or "out-of-sample", so optimistic in-sample numbers are
    never mistaken for out-of-sample ones."""
    fe, dd = mc.final_equity_percentiles, mc.max_drawdown_percentiles
    scope = f"{label}, " if label else ""
    lines = [f"Monte Carlo ({scope}circular block bootstrap, "
             f"{mc.n_sims:,} simulations):",
             "  final equity percentiles:"]
    lines += [f"    p{p:<3} {fe[p]:>12,.2f}  ({fe[p] / initial_balance - 1:+.1%})"
              for p in sorted(fe)]
    lines.append("  max drawdown percentiles:")
    lines += [f"    p{p:<3} -{dd[p]:.1%}" for p in sorted(dd)]
    lines.append(f"  probability of loss            : {mc.prob_loss:.1%}")
    lines.append(f"  probability of ruin (DD > {mc.ruin_threshold:.0%}): {mc.prob_ruin:.1%}")
    return "\n".join(lines)
