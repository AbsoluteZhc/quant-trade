"""factor_studio/library/compiler.py — turn YAML formula text into callable.

Security model: formulas are evaluated with a restricted `eval` where:
  - only whitelisted helpers (`zscore`, `oi_change`, `oi_std`, `rank`) are callable
  - only columns from the input DataFrame are resolvable
  - builtins are disabled

Any attribute access, import, or dunder lookup is rejected at compile time via AST scan.
"""
import ast
import re
import numpy as np
import pandas as pd
from typing import Callable
from contracts import FactorDefinition, FactorValue


_SAFE_FUNCS = {
    "zscore": lambda s, window: (s - s.rolling(window).mean()) / (s.rolling(window).std() + 1e-10),
    "oi_change": lambda s, window: s - s.shift(window),
    "oi_std": lambda s, window: s.rolling(window).std(),
    "rank": lambda s: s.rank(pct=True),
    "abs": lambda s: s.abs() if hasattr(s, "abs") else abs(s),
    "clip": lambda s, lo, hi: s.clip(lo, hi) if hasattr(s, "clip") else np.clip(s, lo, hi),
    "log": lambda s: np.log(np.abs(s) + 1e-10) * np.sign(s),
}

_DISALLOWED_NODES = (ast.Attribute, ast.Import, ast.ImportFrom, ast.Lambda,
                     ast.FunctionDef, ast.ClassDef, ast.Subscript, ast.Delete)


class FactorCompiler:
    def compile(self, fd: FactorDefinition) -> Callable[[pd.DataFrame], list[FactorValue]]:
        expr = self._rewrite_call_windows(fd.formula, fd.params)
        self._reject_unsafe(expr)
        # Pre-parse to validate
        tree = ast.parse(expr, mode="eval")

        def run(df: pd.DataFrame) -> list[FactorValue]:
            # Build env: helpers + every column as a Series
            env = dict(_SAFE_FUNCS)
            for col in df.columns:
                env[col] = df[col]
            series = eval(compile(tree, "<factor>", "eval"), {"__builtins__": {}}, env)
            if np.isscalar(series):
                series = pd.Series([series] * len(df))
            if not isinstance(series, pd.Series):
                series = pd.Series(series)
            out = []
            for i, (ts, sym, v) in enumerate(zip(df["timestamp"], df["symbol"], series)):
                out.append(FactorValue(
                    timestamp=ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts,
                    symbol=str(sym),
                    factor_name=fd.name,
                    value=float(v) if pd.notna(v) else float("nan"),
                ))
            return out
        return run

    def _rewrite_call_windows(self, formula: str, params: dict) -> str:
        """If params provides window/lookback/etc., override the literal inside the formula text.

        Example: formula 'zscore(funding_rate, window=720)' with params {window: 20}
                 becomes 'zscore(funding_rate, window=20)'.
        """
        out = formula
        for key, value in params.items():
            # window=720, lookback=20, short_window=20, etc.
            out = re.sub(rf"\b{re.escape(key)}\s*=\s*\d+", f"{key}={value}", out)
        # Bare `returns_N`, `volatility_N`, `volume_ratio` pass through (columns will exist).
        return out

    def _reject_unsafe(self, expr: str) -> None:
        if "__" in expr:
            raise ValueError(f"unsafe formula (dunder): {expr!r}")
        tree = ast.parse(expr, mode="eval")
        for node in ast.walk(tree):
            if isinstance(node, _DISALLOWED_NODES):
                raise ValueError(f"disallowed node {type(node).__name__} in formula {expr!r}")
            if isinstance(node, ast.Call):
                # Only allow calls whose func is a bare Name
                if not isinstance(node.func, ast.Name):
                    raise ValueError(f"disallowed call shape in formula {expr!r}")
                if node.func.id not in _SAFE_FUNCS:
                    raise ValueError(f"unknown function {node.func.id!r} in formula {expr!r}")
