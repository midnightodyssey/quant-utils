"""Offline check of what the test suite leaves open.

The tests import from submodules and compare prices and backtests with each other or with
inequalities. This checks every ``__all__`` name, version agreement, one textbook option
price and one hand-computed backtest. Synthetic data only, writes nothing.

The engine computes in float, so ``Decimal`` expectations are compared with a tolerance.
"""

from __future__ import annotations

import importlib
import math
import pkgutil
import re
import sys
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

PRICE_TOLERANCE = 1e-4
RETURN_TOLERANCE = 1e-12

failures: list[str] = []


def check(name: str, passed: bool, detail: str = "") -> None:
    """Print one result and remember a failure."""
    print(f"{'ok  ' if passed else 'FAIL'}  {name} {detail}".rstrip())
    if not passed:
        failures.append(name)


def close(actual: float, expected: str, tolerance: float) -> bool:
    """Compare an engine float with a Decimal literal."""
    return math.isclose(actual, float(Decimal(expected)), rel_tol=0.0, abs_tol=tolerance)


def check_exports() -> None:
    """Every name in each package's ``__all__`` resolves."""
    package = importlib.import_module("quant_utils")
    names = ["quant_utils"] + [
        info.name
        for info in pkgutil.walk_packages(package.__path__, "quant_utils.")
        if info.ispkg
    ]
    for name in names:
        module = importlib.import_module(name)
        missing = [n for n in getattr(module, "__all__", []) if not hasattr(module, n)]
        check(f"{name}.__all__", not missing, f"missing {missing}" if missing else "")


def check_version() -> None:
    """pyproject, ``__version__`` and the newest changelog heading agree."""
    found = {}
    for label, path, pattern in (
        ("pyproject", "pyproject.toml", r'^version = "([^"]+)"'),
        ("__version__", "src/quant_utils/__init__.py", r'^__version__ = "([^"]+)"'),
        ("CHANGELOG", "CHANGELOG.md", r"^## (\S+)"),
    ):
        match = re.search(pattern, (ROOT / path).read_text(encoding="utf-8"), re.MULTILINE)
        found[label] = match.group(1) if match else None
    check("versions agree", None not in found.values() and len(set(found.values())) == 1, str(found))


def check_option_price() -> None:
    """Hull's textbook case: S=42, K=40, r=10%, vol=20%, T=0.5."""
    from quant_utils import black_scholes_price

    for option_type, expected in (("call", "4.759422"), ("put", "0.808599")):
        price = black_scholes_price(42.0, 40.0, 0.5, 0.10, 0.20, option_type)
        check(f"{option_type} price", close(price, expected, PRICE_TOLERANCE), f"{price:.6f}")


def check_backtest() -> None:
    """Long for two bars on 100, 110, 99, 99 with 40 bps cost per position change."""
    import pandas as pd

    from quant_utils import run_backtest

    index = pd.bdate_range("2020-01-01", periods=4)
    prices = pd.Series([100.0, 110.0, 99.0, 99.0], index=index)
    signals = pd.Series([1.0, 1.0, 0.0, 0.0], index=index)
    result = run_backtest(signals, prices, slippage=0.001, commission=0.002)

    returns = result.returns.iloc[1:].tolist()
    expected = ("0.096", "-0.1", "-0.004")
    check(
        "backtest net returns",
        len(returns) == len(expected)
        and all(close(a, e, RETURN_TOLERANCE) for a, e in zip(returns, expected)),
        str([round(r, 6) for r in returns]),
    )
    final = float(result.equity_curve.iloc[-1])
    check("backtest final equity", close(final, "0.9824544", RETURN_TOLERANCE), f"{final:.7f}")
    check("backtest trades", result.trades == 2, str(result.trades))


def main() -> int:
    """Run all checks against this tree and return the exit code."""
    origin = Path(importlib.import_module("quant_utils").__file__).resolve()
    if ROOT / "src" not in origin.parents:
        print(f"quant_utils imported from {origin}, not from {ROOT / 'src'}: set PYTHONPATH")
        print("SMOKE FAIL")
        return 1

    check_exports()
    check_version()
    check_option_price()
    check_backtest()

    if failures:
        print(f"SMOKE FAIL: {', '.join(failures)}")
        return 1
    print("SMOKE OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
