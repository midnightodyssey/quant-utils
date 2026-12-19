"""
quant_utils.risk.metrics
─────────────────────────────────────────────────────────────────────────────
Risk metrics for evaluating strategy performance.

All functions take a pandas Series of DAILY returns (e.g. 0.012 = 1.2% day).
All annualisation uses 252 trading days.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

TRADING_DAYS = 252


def sharpe(returns: pd.Series, risk_free_rate: float = 0.05) -> float:
    """
    Sharpe Ratio — annualised excess return per unit of total volatility.

    Formula:
        Sharpe = (mean_daily_return - daily_rf) / std_daily_return × √252

    Where daily_rf = annual_rf / 252

    Why it matters:
        The universal benchmark for strategy quality. A Sharpe of 1.0 means
        you earn one unit of return for every unit of risk taken.

    Weaknesses (know these):
        - Assumes returns are normally distributed (fat tails understated)
        - Penalises upside volatility the same as downside
        - Sensitive to the choice of risk-free rate
        - Can be gamed by smoothing returns (e.g. monthly reporting)

    Args:
        returns:        daily return series (e.g. 0.01 = 1%)
        risk_free_rate: annual risk-free rate (default 5% = 0.05)

    Returns:
        Annualised Sharpe ratio (float)
    """
    if returns.std() == 0:
        return 0.0
    daily_rf = risk_free_rate / TRADING_DAYS
    excess = returns - daily_rf
    return float(excess.mean() / excess.std() * np.sqrt(TRADING_DAYS))


def sortino(returns: pd.Series, risk_free_rate: float = 0.05) -> float:
    """
    Sortino Ratio — like Sharpe, but only penalises downside volatility.

    Formula:
        Sortino = (mean_annual_excess) / downside_deviation

    Where downside_deviation = √( mean( min(excess, 0)² ) ) × √252, taken
    over the FULL sample — every observation contributes, and up-days
    contribute exactly zero. Dividing by the count of down-days instead of
    by N inflates the ratio and distorts ranking across strategies.

    Why it's better than Sharpe for traders:
        A strategy that makes 5% most days and occasionally makes 10% will
        look "volatile" to Sharpe — but that's good volatility. Sortino
        ignores it. Only losses count against you.

    Rule of thumb:
        Sortino > 2.0 = excellent
        Sortino > 1.0 = acceptable

    Zero-downside convention (owner decision, 0.3.0):
        - downside deviation == 0 and mean excess return > 0 -> ``+inf``
          (numerator positive, denominator zero; the empyrical/quantstats
          convention). A flawless book ranks above every finite score.
        - downside deviation == 0 and mean excess return == 0 -> ``0.0``
          (e.g. every return equals the daily risk-free rate, or an all-zero
          series at rf=0: the book earned nothing over the benchmark).
        - downside deviation == 0 with negative mean excess cannot occur: a
          negative mean excess needs at least one negative observation, which
          makes the downside deviation positive. The code still returns
          ``0.0`` for that branch rather than guess.
        - empty input -> ``0.0`` (unchanged).
        Callers that average, ``round()`` or serialise this value must handle
        ``inf`` explicitly (JSON has no infinity).

    Args:
        returns:        daily return series
        risk_free_rate: annual risk-free rate (default 5%)

    Returns:
        Annualised Sortino ratio (float)
    """
    if len(returns) == 0:
        return 0.0

    daily_rf = risk_free_rate / TRADING_DAYS
    excess = returns - daily_rf

    shortfall = np.minimum(excess, 0.0)
    downside_std = np.sqrt((shortfall**2).mean()) * np.sqrt(TRADING_DAYS)

    ann_excess = excess.mean() * TRADING_DAYS

    if downside_std == 0:
        return float("inf") if ann_excess > 0 else 0.0

    return float(ann_excess / downside_std)


def max_drawdown(returns: pd.Series) -> float:
    """
    Maximum Drawdown — largest peak-to-trough decline in the equity curve.

    How it works:
        1. Build the equity curve: (1 + r1)(1 + r2)..., seeded with the
           starting capital 1.0 so the high-water mark starts at 1.0. A loss
           on the very first bar therefore counts as drawdown (measured from
           the capital committed). The seed bar is internal: it has drawdown
           zero and is never part of the result or any index.
        2. Track the running maximum (the "high water mark")
        3. Drawdown at each point = (current - peak) / peak
        4. MDD = the worst (most negative) drawdown ever

    Args:
        returns: daily return series

    Returns:
        Max drawdown as a negative float (e.g. -0.15 = -15%); 0.0 when the
        curve never falls below its running peak. Empty input returns nan
        (unchanged from 0.2.0).
    """
    if len(returns) == 0:
        return float("nan")

    # Positional (RangeIndex) copy: the seed bar never touches the caller's index.
    grown = (1 + returns).cumprod().reset_index(drop=True)
    equity_curve = pd.concat([pd.Series([1.0]), grown], ignore_index=True)
    rolling_peak = equity_curve.cummax()
    drawdown = (equity_curve - rolling_peak) / rolling_peak
    return float(drawdown.min())


def calmar(returns: pd.Series) -> float:
    """
    Calmar Ratio — annualised return divided by absolute max drawdown.

    Formula:
        Calmar = CAGR / |Max Drawdown|

        where CAGR = (final_equity)^(252 / N) − 1, the geometric
        annualisation of the realised equity curve.

    Why geometric and not `mean(returns) × 252`:
        The arithmetic version overstates compounded growth by roughly
        σ²/2, so the overstatement grows with volatility. Numerator and
        denominator must both describe the realised equity path.

    Args:
        returns: daily return series

    Returns:
        Calmar ratio (float). Returns 0.0 if MDD is zero.
    """
    if len(returns) == 0:
        return 0.0

    mdd = abs(max_drawdown(returns))
    if mdd == 0:
        return 0.0

    final_equity = float((1 + returns).prod())
    if final_equity <= 0:
        return float("-inf")

    cagr = final_equity ** (TRADING_DAYS / len(returns)) - 1
    return float(cagr / mdd)


def var_parametric(
    returns: pd.Series,
    confidence: float = 0.95,
    horizon: int = 1,
) -> float:
    """
    Parametric Value at Risk — maximum expected loss at a confidence level.

    Assumes returns are normally distributed (parametric = model-based).

    Formula:
        VaR = -(μ + z × σ) × √horizon

    Where z = inverse normal CDF at (1 - confidence).

    Interpretation:
        95% 1-day VaR = 2% means:
        "On 95% of days, losses will not exceed 2%"

    Key limitation:
        Assumes normality — real returns have fat tails. Parametric VaR
        typically underestimates tail losses in crisis periods.

    Args:
        returns:    daily return series
        confidence: e.g. 0.95 for 95% VaR
        horizon:    holding period in days (default 1)

    Returns:
        VaR as a positive number (e.g. 0.02 = 2% loss)
    """
    mu = returns.mean()
    sigma = returns.std()
    z = norm.ppf(1 - confidence)
    var = -(mu + z * sigma) * np.sqrt(horizon)
    return float(var)


def cvar(
    returns: pd.Series,
    confidence: float = 0.95,
) -> float:
    """
    Conditional Value at Risk (Expected Shortfall) — average loss in the
    worst (1 - confidence)% of scenarios.

    Formula:
        CVaR = -mean(returns where returns ≤ VaR_threshold)

    Interpretation:
        95% CVaR = 3.5% means:
        "On the worst 5% of days, the average loss is 3.5%"

    Args:
        returns:    daily return series
        confidence: e.g. 0.95 (looks at worst 5% of days)

    Returns:
        CVaR as a positive number (e.g. 0.035 = 3.5% average tail loss)
    """
    threshold = returns.quantile(1 - confidence)
    tail_losses = returns[returns <= threshold]

    if len(tail_losses) == 0:
        return 0.0

    return float(-tail_losses.mean())


def risk_summary(returns: pd.Series, risk_free_rate: float = 0.05) -> dict:
    """
    Run all six risk metrics at once and return as a labelled dict.

    Args:
        returns:        daily return series
        risk_free_rate: annual risk-free rate

    Returns:
        dict with all six metrics, values rounded to 4dp
    """
    return {
        "Sharpe Ratio": round(sharpe(returns, risk_free_rate), 4),
        "Sortino Ratio": round(sortino(returns, risk_free_rate), 4),
        "Max Drawdown": round(max_drawdown(returns), 4),
        "Calmar Ratio": round(calmar(returns), 4),
        "VaR (95%, 1-day)": round(var_parametric(returns, 0.95), 4),
        "CVaR (95%, 1-day)": round(cvar(returns, 0.95), 4),
    }
