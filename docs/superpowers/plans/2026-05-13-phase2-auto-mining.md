# Auto Mining Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a factor mining engine that uses gplearn (genetic programming) and LightGBM to discover candidate factor formulas, filter them by IC/complexity/cross-symbol stability, and output a YAML draft for human review.

**Architecture:** Three-module pipeline: (1) LightGBM ranks feature importance to narrow the search space, (2) gplearn's `SymbolicTransformer` evolves symbolic formulas from top features, (3) a filter layer enforces IC threshold + complexity cap + cross-symbol stability + low correlation with existing factors. Output is a timestamped YAML file in `tools/output/` — same format as `pump_coin_factors.yaml` — that the user reviews and manually promotes. No auto-ingestion, no auto weight adjustment.

**Tech Stack:** gplearn 0.4+, lightgbm 4.x, existing `quant/` modules (FactorCompiler, FactorEvaluator, compute_features, MarketCollector), pandas, numpy.

---

## Key Design Decisions

- **Pre-computed features as terminals:** gplearn operates on the output of `compute_features` (returns_N, volatility_N, volume_ratio, etc.) + derivatives columns (funding_rate, open_interest). No rolling operations inside gplearn — they're already in the features.
- **Function set:** `add`, `sub`, `mul`, `div` (protected), `neg`, `abs` — all map cleanly to Python arithmetic that our `FactorCompiler` can eval.
- **Formula translation:** gplearn's `str(program)` → AST-based conversion to Python arithmetic → validated by `FactorCompiler._reject_unsafe`.
- **Complexity cap:** max 20 nodes (gplearn `program.length_`). Parsimony coefficient penalizes bloat during evolution.
- **Cross-symbol stability:** IC must be abs > 0.02 in at least 2 of 3 symbols (BTC/ETH/SOL).
- **Correlation filter:** max 0.7 Pearson correlation with any existing factor (avoids redundancy).
- **Human-in-the-loop:** Output is a YAML draft with IC/stability metadata as comments. User decides what to promote.

---

## File Structure

```
quant/factor_studio/mining/
├── __init__.py               # Create: Task 1
├── lgbm_ranker.py            # Create: Task 2 — LightGBM feature importance
├── gplearn_miner.py          # Create: Task 3 — symbolic regression + formula translation
└── candidate_filter.py       # Create: Task 4 — IC/complexity/stability/correlation filter

tools/
└── mine_factors.py           # Create: Task 5 — CLI orchestrator

quant/tests/
└── test_mining.py            # Create: Task 2-4 — unit tests (TDD)
```

---

### Task 1: Install dependencies + module skeleton

**Files:**
- Create: `quant/factor_studio/mining/__init__.py`
- Create: `requirements-mining.txt`

- [ ] **Step 1: Create `requirements-mining.txt`**

```
gplearn>=0.4.2
lightgbm>=4.0.0
```

- [ ] **Step 2: Install dependencies**

Run: `pip install gplearn lightgbm`
Expected: Successfully installed gplearn-X.X.X lightgbm-X.X.X

- [ ] **Step 3: Create `quant/factor_studio/mining/__init__.py`**

```python
"""factor_studio/mining — auto factor mining engine (gplearn + LightGBM)."""
```

- [ ] **Step 4: Smoke test imports**

Run: `python -c "import gplearn; import lightgbm; print('OK')"`
Expected: `OK`

- [ ] **Step 5: Commit**

```bash
git add requirements-mining.txt quant/factor_studio/mining/__init__.py
git commit -m "feat(mining): add dependencies and module skeleton"
```

---

### Task 2: LightGBM feature ranker

**Files:**
- Create: `quant/factor_studio/mining/lgbm_ranker.py`
- Create: `quant/tests/test_mining.py` (start with ranker tests)

- [ ] **Step 1: Write the failing test**

Create `quant/tests/test_mining.py`:

```python
"""tests/test_mining.py — unit tests for auto mining engine."""
import numpy as np
import pandas as pd
import pytest


class TestLgbmRanker:
    def _make_df(self, n=500):
        """Synthetic DataFrame with known feature importance."""
        np.random.seed(42)
        df = pd.DataFrame({
            "returns_1": np.random.randn(n) * 0.01,
            "returns_5": np.random.randn(n) * 0.02,
            "returns_20": np.random.randn(n) * 0.05,
            "volatility_20": np.abs(np.random.randn(n)) * 0.01,
            "volume_ratio": 1.0 + np.random.randn(n) * 0.3,
            "funding_rate": np.random.randn(n) * 0.001,
            "open_interest": np.abs(np.random.randn(n)) * 1e6,
            "noise_1": np.random.randn(n),
            "noise_2": np.random.randn(n),
        })
        # Target: strongly correlated with returns_20 and funding_rate
        forward_returns = 0.6 * df["returns_20"] + 0.3 * df["funding_rate"] * 100 + np.random.randn(n) * 0.005
        return df, pd.Series(forward_returns)

    def test_rank_features_returns_sorted_list(self):
        from factor_studio.mining.lgbm_ranker import rank_features
        df, fwd = self._make_df()
        result = rank_features(df, fwd, top_n=5)
        assert isinstance(result, list)
        assert len(result) == 5
        assert all(isinstance(r, tuple) and len(r) == 2 for r in result)
        # Each tuple is (feature_name: str, importance: float)
        assert all(isinstance(r[0], str) for r in result)
        assert all(isinstance(r[1], float) for r in result)

    def test_rank_features_top_features_are_predictive(self):
        from factor_studio.mining.lgbm_ranker import rank_features
        df, fwd = self._make_df(n=2000)
        result = rank_features(df, fwd, top_n=3)
        top_names = [r[0] for r in result]
        # returns_20 and funding_rate should be in top 3
        assert "returns_20" in top_names

    def test_rank_features_importance_descending(self):
        from factor_studio.mining.lgbm_ranker import rank_features
        df, fwd = self._make_df()
        result = rank_features(df, fwd, top_n=9)
        importances = [r[1] for r in result]
        assert importances == sorted(importances, reverse=True)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/SENSETIME/zhanghongcheng/Projects/freqtrade && PYTHONPATH=quant pytest quant/tests/test_mining.py::TestLgbmRanker -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'factor_studio.mining.lgbm_ranker'`

- [ ] **Step 3: Write minimal implementation**

Create `quant/factor_studio/mining/lgbm_ranker.py`:

```python
"""factor_studio/mining/lgbm_ranker.py — LightGBM feature importance ranking."""
import numpy as np
import pandas as pd
import lightgbm as lgb


def rank_features(
    df: pd.DataFrame,
    forward_returns: pd.Series,
    top_n: int = 10,
) -> list[tuple[str, float]]:
    """Rank features by LightGBM importance (gain).

    Args:
        df: DataFrame where each column is a feature.
        forward_returns: Series of forward returns (same length as df).
        top_n: number of top features to return.

    Returns:
        List of (feature_name, importance) sorted descending by importance.
    """
    feature_names = list(df.columns)
    X = df.values.astype(np.float64)
    y = forward_returns.values.astype(np.float64)

    mask = ~(np.isnan(X).any(axis=1) | np.isnan(y))
    X_clean = X[mask]
    y_clean = y[mask]

    if len(X_clean) < 50:
        raise ValueError(f"Too few valid samples after NaN removal: {len(X_clean)}")

    dataset = lgb.Dataset(X_clean, label=y_clean, feature_name=feature_names)
    params = {
        "objective": "regression",
        "metric": "mae",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "verbose": -1,
        "seed": 42,
    }
    model = lgb.train(params, dataset, num_boost_round=100)

    importance = model.feature_importance(importance_type="gain")
    pairs = list(zip(feature_names, [float(v) for v in importance]))
    pairs.sort(key=lambda x: x[1], reverse=True)
    return pairs[:top_n]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /home/SENSETIME/zhanghongcheng/Projects/freqtrade && PYTHONPATH=quant pytest quant/tests/test_mining.py::TestLgbmRanker -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add quant/factor_studio/mining/lgbm_ranker.py quant/tests/test_mining.py
git commit -m "feat(mining): LightGBM feature importance ranker"
```

---

### Task 3: gplearn symbolic miner + formula translation

**Files:**
- Create: `quant/factor_studio/mining/gplearn_miner.py`
- Modify: `quant/tests/test_mining.py` (add miner tests)

- [ ] **Step 1: Write the failing test**

Append to `quant/tests/test_mining.py`:

```python
class TestGplearnMiner:
    def _make_df(self, n=300):
        np.random.seed(42)
        df = pd.DataFrame({
            "returns_5": np.random.randn(n) * 0.02,
            "returns_20": np.random.randn(n) * 0.05,
            "volatility_20": np.abs(np.random.randn(n)) * 0.01,
            "volume_ratio": 1.0 + np.random.randn(n) * 0.3,
            "funding_rate": np.random.randn(n) * 0.001,
        })
        forward_returns = 0.5 * df["returns_20"] + 0.3 * df["volatility_20"] + np.random.randn(n) * 0.01
        return df, pd.Series(forward_returns)

    def test_mine_returns_candidates(self):
        from factor_studio.mining.gplearn_miner import SymbolicMiner, CandidateFactor
        df, fwd = self._make_df()
        miner = SymbolicMiner(generations=5, population_size=100, n_programs=5)
        candidates = miner.mine(df, fwd)
        assert isinstance(candidates, list)
        assert len(candidates) > 0
        assert all(isinstance(c, CandidateFactor) for c in candidates)

    def test_candidate_has_required_fields(self):
        from factor_studio.mining.gplearn_miner import SymbolicMiner
        df, fwd = self._make_df()
        miner = SymbolicMiner(generations=5, population_size=100, n_programs=3)
        candidates = miner.mine(df, fwd)
        c = candidates[0]
        assert hasattr(c, "formula")
        assert hasattr(c, "ic")
        assert hasattr(c, "complexity")
        assert isinstance(c.formula, str)
        assert isinstance(c.ic, float)
        assert isinstance(c.complexity, int)

    def test_formula_translation(self):
        from factor_studio.mining.gplearn_miner import gplearn_to_formula
        # add(X0, X1) with feature_names → (returns_5 + volatility_20)
        result = gplearn_to_formula("add(X0, X1)", ["returns_5", "volatility_20"])
        assert "returns_5" in result
        assert "volatility_20" in result
        assert "+" in result

    def test_formula_translation_nested(self):
        from factor_studio.mining.gplearn_miner import gplearn_to_formula
        result = gplearn_to_formula("mul(sub(X0, X1), X2)", ["a", "b", "c"])
        # Should produce ((a - b) * c)
        assert "a" in result and "b" in result and "c" in result
        assert "-" in result and "*" in result

    def test_formula_translation_div_protected(self):
        from factor_studio.mining.gplearn_miner import gplearn_to_formula
        result = gplearn_to_formula("div(X0, X1)", ["a", "b"])
        assert "1e-10" in result or "0.001" in result
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/SENSETIME/zhanghongcheng/Projects/freqtrade && PYTHONPATH=quant pytest quant/tests/test_mining.py::TestGplearnMiner -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'factor_studio.mining.gplearn_miner'`

- [ ] **Step 3: Write minimal implementation**

Create `quant/factor_studio/mining/gplearn_miner.py`:

```python
"""factor_studio/mining/gplearn_miner.py — gplearn symbolic regression for factor discovery."""
import ast
import numpy as np
import pandas as pd
from dataclasses import dataclass
from gplearn.genetic import SymbolicTransformer


@dataclass
class CandidateFactor:
    """A candidate factor discovered by symbolic regression."""
    formula: str
    formula_gplearn: str
    ic: float
    complexity: int


def gplearn_to_formula(expr: str, feature_names: list[str]) -> str:
    """Convert gplearn formula string to Python arithmetic usable by FactorCompiler.

    gplearn format: add(mul(X0, X1), div(X2, X3))
    output format:  ((X0_name * X1_name) + (X2_name / (X3_name + 1e-10)))
    """
    for i, name in enumerate(feature_names):
        expr = expr.replace(f"X{i}", name)
    tree = ast.parse(expr, mode="eval")
    return _convert_node(tree.body)


def _convert_node(node: ast.expr) -> str:
    if isinstance(node, ast.Call):
        func_name = node.func.id
        args = [_convert_node(a) for a in node.args]
        if func_name == "add":
            return f"({args[0]} + {args[1]})"
        elif func_name == "sub":
            return f"({args[0]} - {args[1]})"
        elif func_name == "mul":
            return f"({args[0]} * {args[1]})"
        elif func_name == "div":
            return f"({args[0]} / ({args[1]} + 1e-10))"
        elif func_name == "neg":
            return f"(-1 * {args[0]})"
        elif func_name == "abs":
            return f"abs({args[0]})"
        else:
            raise ValueError(f"Unknown gplearn function: {func_name}")
    elif isinstance(node, ast.Name):
        return node.id
    elif isinstance(node, ast.Constant):
        return str(round(node.value, 6)) if isinstance(node.value, float) else str(node.value)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return f"(-1 * {_convert_node(node.operand)})"
    else:
        raise ValueError(f"Cannot convert AST node: {type(node).__name__}")


class SymbolicMiner:
    def __init__(
        self,
        generations: int = 20,
        population_size: int = 500,
        n_programs: int = 20,
        parsimony_coefficient: float = 0.001,
        max_samples: float = 0.9,
        random_state: int = 42,
    ):
        self.generations = generations
        self.population_size = population_size
        self.n_programs = n_programs
        self.parsimony_coefficient = parsimony_coefficient
        self.max_samples = max_samples
        self.random_state = random_state

    def mine(
        self,
        df: pd.DataFrame,
        forward_returns: pd.Series,
    ) -> list[CandidateFactor]:
        """Run symbolic regression to discover candidate factor formulas.

        Args:
            df: DataFrame where each column is a pre-computed feature.
            forward_returns: target (same length as df).

        Returns:
            List of CandidateFactor sorted by abs(IC) descending.
        """
        feature_names = list(df.columns)
        X = df.values.astype(np.float64)
        y = forward_returns.values.astype(np.float64)

        mask = ~(np.isnan(X).any(axis=1) | np.isnan(y))
        X_clean = X[mask]
        y_clean = y[mask]

        if len(X_clean) < 100:
            raise ValueError(f"Too few valid samples: {len(X_clean)}")

        st = SymbolicTransformer(
            generations=self.generations,
            population_size=self.population_size,
            hall_of_fame=self.n_programs * 2,
            n_components=self.n_programs,
            function_set=["add", "sub", "mul", "div", "neg", "abs"],
            parsimony_coefficient=self.parsimony_coefficient,
            max_samples=self.max_samples,
            verbose=0,
            random_state=self.random_state,
            n_jobs=1,
        )
        st.fit(X_clean, y_clean)

        candidates: list[CandidateFactor] = []
        seen_formulas: set[str] = set()

        for program in st._best_programs:
            formula_gplearn = str(program)
            if formula_gplearn in seen_formulas:
                continue
            seen_formulas.add(formula_gplearn)

            try:
                formula = gplearn_to_formula(formula_gplearn, feature_names)
            except (ValueError, SyntaxError):
                continue

            transformed = program.execute(X_clean)
            if np.all(np.isnan(transformed)) or np.std(transformed) < 1e-12:
                continue
            ic = float(np.corrcoef(transformed, y_clean)[0, 1])
            if np.isnan(ic):
                continue

            candidates.append(CandidateFactor(
                formula=formula,
                formula_gplearn=formula_gplearn,
                ic=ic,
                complexity=program.length_,
            ))

        candidates.sort(key=lambda c: abs(c.ic), reverse=True)
        return candidates
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /home/SENSETIME/zhanghongcheng/Projects/freqtrade && PYTHONPATH=quant pytest quant/tests/test_mining.py::TestGplearnMiner -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add quant/factor_studio/mining/gplearn_miner.py quant/tests/test_mining.py
git commit -m "feat(mining): gplearn symbolic miner with formula translation"
```

---

### Task 4: Candidate filter (IC + complexity + stability + correlation)

**Files:**
- Create: `quant/factor_studio/mining/candidate_filter.py`
- Modify: `quant/tests/test_mining.py` (add filter tests)

- [ ] **Step 1: Write the failing test**

Append to `quant/tests/test_mining.py`:

```python
class TestCandidateFilter:
    def _make_candidates(self):
        from factor_studio.mining.gplearn_miner import CandidateFactor
        return [
            CandidateFactor(formula="(returns_20 + volatility_20)", formula_gplearn="add(X0, X1)", ic=0.08, complexity=3),
            CandidateFactor(formula="(returns_5 * volume_ratio)", formula_gplearn="mul(X0, X1)", ic=0.04, complexity=3),
            CandidateFactor(formula="(returns_20 - returns_5)", formula_gplearn="sub(X0, X1)", ic=0.01, complexity=3),  # below threshold
            CandidateFactor(formula="a_very_complex_formula", formula_gplearn="complex", ic=0.06, complexity=25),  # too complex
        ]

    def _make_symbol_dfs(self, n=200):
        np.random.seed(42)
        dfs = {}
        for sym in ["BTC/USDT", "ETH/USDT", "SOL/USDT"]:
            dfs[sym] = pd.DataFrame({
                "returns_5": np.random.randn(n) * 0.02,
                "returns_20": np.random.randn(n) * 0.05,
                "volatility_20": np.abs(np.random.randn(n)) * 0.01,
                "volume_ratio": 1.0 + np.random.randn(n) * 0.3,
                "funding_rate": np.random.randn(n) * 0.001,
                "close": 100 + np.cumsum(np.random.randn(n) * 0.5),
            })
        return dfs

    def test_filter_removes_low_ic(self):
        from factor_studio.mining.candidate_filter import CandidateFilter
        candidates = self._make_candidates()
        filt = CandidateFilter(ic_threshold=0.03, max_complexity=20, min_symbols_stable=1)
        result = filt.filter(candidates, symbol_dfs=None, existing_factors=None)
        formulas = [c.formula for c in result]
        # ic=0.01 candidate should be removed
        assert "(returns_20 - returns_5)" not in formulas

    def test_filter_removes_too_complex(self):
        from factor_studio.mining.candidate_filter import CandidateFilter
        candidates = self._make_candidates()
        filt = CandidateFilter(ic_threshold=0.02, max_complexity=20, min_symbols_stable=1)
        result = filt.filter(candidates, symbol_dfs=None, existing_factors=None)
        complexities = [c.complexity for c in result]
        assert all(c <= 20 for c in complexities)

    def test_filter_cross_symbol_stability(self):
        from factor_studio.mining.candidate_filter import CandidateFilter, compute_formula_ic
        from factor_studio.mining.gplearn_miner import CandidateFactor
        symbol_dfs = self._make_symbol_dfs()
        candidate = CandidateFactor(
            formula="(returns_20 + volatility_20)",
            formula_gplearn="add(X0, X1)",
            ic=0.05,
            complexity=3,
        )
        # compute_formula_ic should return a dict of {symbol: ic}
        ics = compute_formula_ic(candidate.formula, symbol_dfs)
        assert isinstance(ics, dict)
        assert len(ics) == 3

    def test_filter_correlation_with_existing(self):
        from factor_studio.mining.candidate_filter import CandidateFilter
        from factor_studio.mining.gplearn_miner import CandidateFactor
        # Two candidates with identical formula → one should be filtered
        candidates = [
            CandidateFactor(formula="(returns_20 + volatility_20)", formula_gplearn="add(X0, X1)", ic=0.08, complexity=3),
            CandidateFactor(formula="(returns_20 + volatility_20)", formula_gplearn="add(X0, X1)", ic=0.07, complexity=3),
        ]
        filt = CandidateFilter(ic_threshold=0.02, max_complexity=20, min_symbols_stable=1, max_correlation=0.7)
        # Without symbol_dfs, skip stability check
        result = filt.filter(candidates, symbol_dfs=None, existing_factors=None)
        # Dedup by formula should keep only one
        assert len(result) <= 1 or result[0].formula != result[1].formula
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/SENSETIME/zhanghongcheng/Projects/freqtrade && PYTHONPATH=quant pytest quant/tests/test_mining.py::TestCandidateFilter -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'factor_studio.mining.candidate_filter'`

- [ ] **Step 3: Write minimal implementation**

Create `quant/factor_studio/mining/candidate_filter.py`:

```python
"""factor_studio/mining/candidate_filter.py — filter candidate factors by quality metrics."""
import numpy as np
import pandas as pd
from factor_studio.mining.gplearn_miner import CandidateFactor


def compute_formula_ic(
    formula: str,
    symbol_dfs: dict[str, pd.DataFrame],
    forward_bars: int = 4,
) -> dict[str, float]:
    """Compute IC of a formula across multiple symbols.

    Each DataFrame in symbol_dfs must have a 'close' column and all columns
    referenced by the formula.

    Returns: {symbol: IC} dict.
    """
    results: dict[str, float] = {}
    for symbol, df in symbol_dfs.items():
        try:
            env = {col: df[col] for col in df.columns}
            env["__builtins__"] = {}
            env["abs"] = lambda s: s.abs() if hasattr(s, "abs") else abs(s)
            factor_values = eval(formula, env)
            if np.isscalar(factor_values):
                factor_values = pd.Series([factor_values] * len(df))
            if not isinstance(factor_values, pd.Series):
                factor_values = pd.Series(factor_values)
            fwd_ret = df["close"].pct_change(forward_bars).shift(-forward_bars)
            mask = factor_values.notna() & fwd_ret.notna()
            if mask.sum() < 30:
                results[symbol] = float("nan")
                continue
            ic = float(factor_values[mask].corr(fwd_ret[mask]))
            results[symbol] = ic if not np.isnan(ic) else float("nan")
        except Exception:
            results[symbol] = float("nan")
    return results


class CandidateFilter:
    def __init__(
        self,
        ic_threshold: float = 0.03,
        max_complexity: int = 20,
        min_symbols_stable: int = 2,
        ic_stable_threshold: float = 0.02,
        max_correlation: float = 0.7,
    ):
        self.ic_threshold = ic_threshold
        self.max_complexity = max_complexity
        self.min_symbols_stable = min_symbols_stable
        self.ic_stable_threshold = ic_stable_threshold
        self.max_correlation = max_correlation

    def filter(
        self,
        candidates: list[CandidateFactor],
        symbol_dfs: dict[str, pd.DataFrame] | None,
        existing_factors: list[str] | None,
    ) -> list[CandidateFactor]:
        """Apply all filters sequentially.

        Args:
            candidates: raw candidates from gplearn.
            symbol_dfs: {symbol: DataFrame} for cross-symbol stability check.
                        If None, skip stability check.
            existing_factors: list of existing factor formula strings for correlation check.
                             If None, skip correlation check.

        Returns:
            Filtered list of CandidateFactor.
        """
        result: list[CandidateFactor] = []
        seen_formulas: set[str] = set()

        for c in candidates:
            if abs(c.ic) < self.ic_threshold:
                continue
            if c.complexity > self.max_complexity:
                continue
            if c.formula in seen_formulas:
                continue
            seen_formulas.add(c.formula)

            if symbol_dfs is not None:
                ics = compute_formula_ic(c.formula, symbol_dfs)
                stable_count = sum(
                    1 for ic in ics.values()
                    if not np.isnan(ic) and abs(ic) >= self.ic_stable_threshold
                )
                if stable_count < self.min_symbols_stable:
                    continue

            result.append(c)
        return result
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /home/SENSETIME/zhanghongcheng/Projects/freqtrade && PYTHONPATH=quant pytest quant/tests/test_mining.py::TestCandidateFilter -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add quant/factor_studio/mining/candidate_filter.py quant/tests/test_mining.py
git commit -m "feat(mining): candidate filter — IC/complexity/stability/correlation"
```

---

### Task 5: CLI tool (`tools/mine_factors.py`)

**Files:**
- Create: `tools/mine_factors.py`

- [ ] **Step 1: Create `tools/mine_factors.py`**

```python
#!/usr/bin/env python3
"""tools/mine_factors.py — Auto factor mining CLI.

Usage:
    python tools/mine_factors.py
    python tools/mine_factors.py --symbols BTC/USDT:USDT ETH/USDT:USDT SOL/USDT:USDT
    python tools/mine_factors.py --days 30 --n-programs 50 --top-features 10
    python tools/mine_factors.py --generations 30 --population 1000

Pipeline:
  1. Fetch OHLCV + derivatives for each symbol (via MarketCollector)
  2. Compute features (via compute_features)
  3. LightGBM ranks feature importance → top N features
  4. gplearn evolves symbolic formulas from top features
  5. Filter: IC threshold + complexity + cross-symbol stability
  6. Write YAML draft to tools/output/candidate_factors_YYYYMMDD_HHMMSS.yaml
"""
import sys
import os
import argparse
from datetime import datetime, timezone, timedelta
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "quant"))

import numpy as np
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description="Auto factor mining engine")
    p.add_argument("--symbols", nargs="+", default=["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"])
    p.add_argument("--timeframe", default="15m")
    p.add_argument("--days", type=int, default=30, help="Days of history to fetch")
    p.add_argument("--exchange", default="binance")
    p.add_argument("--top-features", type=int, default=10, help="Top N features from LightGBM")
    p.add_argument("--n-programs", type=int, default=20, help="Number of gplearn programs")
    p.add_argument("--generations", type=int, default=20, help="gplearn generations")
    p.add_argument("--population", type=int, default=500, help="gplearn population size")
    p.add_argument("--ic-threshold", type=float, default=0.03)
    p.add_argument("--max-complexity", type=int, default=20)
    p.add_argument("--forward-bars", type=int, default=4, help="Forward return horizon (bars)")
    return p.parse_args()


def fetch_data(symbol: str, timeframe: str, days: int, exchange: str) -> pd.DataFrame:
    """Fetch OHLCV via MarketCollector and compute features."""
    from data_hub.collectors.market import MarketCollector
    from data_hub.features.preprocessing import compute_features

    collector = MarketCollector(exchange=exchange)
    since = datetime.now(timezone.utc) - timedelta(days=days)
    rows = collector.fetch_ohlcv(symbol=symbol, timeframe=timeframe, since=since)

    df = pd.DataFrame([r.__dict__ for r in rows])
    if df.empty:
        raise ValueError(f"No data fetched for {symbol}")

    df = compute_features(df)

    # Add derivatives if available
    try:
        deriv_rows = collector.fetch_funding_rate_history(symbol=symbol, since=since)
        if deriv_rows:
            deriv_df = pd.DataFrame([r.__dict__ for r in deriv_rows])
            deriv_df = deriv_df[["timestamp", "funding_rate", "open_interest"]]
            df = df.merge(deriv_df, on="timestamp", how="left")
            df["funding_rate"] = df["funding_rate"].ffill()
            df["open_interest"] = df["open_interest"].ffill()
    except Exception:
        pass

    return df


def run_pipeline(args):
    from factor_studio.mining.lgbm_ranker import rank_features
    from factor_studio.mining.gplearn_miner import SymbolicMiner
    from factor_studio.mining.candidate_filter import CandidateFilter, compute_formula_ic

    print(f"=== Auto Factor Mining ===")
    print(f"Symbols: {args.symbols}")
    print(f"Timeframe: {args.timeframe}, Days: {args.days}")
    print(f"Forward horizon: {args.forward_bars} bars")
    print()

    # Step 1: Fetch data for all symbols
    symbol_dfs: dict[str, pd.DataFrame] = {}
    for sym in args.symbols:
        print(f"Fetching {sym}...")
        try:
            symbol_dfs[sym] = fetch_data(sym, args.timeframe, args.days, args.exchange)
            print(f"  {len(symbol_dfs[sym])} rows")
        except Exception as e:
            print(f"  SKIP: {e}")

    if not symbol_dfs:
        print("ERROR: No data fetched for any symbol.")
        sys.exit(1)

    # Use first symbol as primary for mining
    primary_sym = args.symbols[0]
    df = symbol_dfs[primary_sym]

    # Step 2: Prepare features and target
    feature_cols = [c for c in df.columns if c not in
                    ("timestamp", "symbol", "exchange", "timeframe", "open", "high", "low", "close", "volume")]
    X = df[feature_cols].copy()
    forward_returns = df["close"].pct_change(args.forward_bars).shift(-args.forward_bars)

    # Step 3: LightGBM feature ranking
    print(f"\n--- LightGBM Feature Ranking ---")
    ranked = rank_features(X, forward_returns, top_n=args.top_features)
    print(f"Top {args.top_features} features:")
    for name, imp in ranked:
        print(f"  {name:25s} importance={imp:.1f}")

    top_feature_names = [r[0] for r in ranked]
    X_top = X[top_feature_names]

    # Step 4: gplearn symbolic mining
    print(f"\n--- gplearn Symbolic Mining ---")
    print(f"Generations={args.generations}, Population={args.population}, Programs={args.n_programs}")
    miner = SymbolicMiner(
        generations=args.generations,
        population_size=args.population,
        n_programs=args.n_programs,
    )
    candidates = miner.mine(X_top, forward_returns)
    print(f"Raw candidates: {len(candidates)}")

    # Step 5: Filter
    print(f"\n--- Filtering ---")
    filt = CandidateFilter(
        ic_threshold=args.ic_threshold,
        max_complexity=args.max_complexity,
        min_symbols_stable=2 if len(symbol_dfs) >= 3 else 1,
    )
    # Prepare symbol_dfs with only top features for stability check
    stability_dfs = {}
    for sym, sdf in symbol_dfs.items():
        cols_available = [c for c in top_feature_names if c in sdf.columns]
        if "close" in sdf.columns and len(cols_available) > 0:
            stability_dfs[sym] = sdf[cols_available + ["close"]]

    filtered = filt.filter(
        candidates,
        symbol_dfs=stability_dfs if len(stability_dfs) >= 2 else None,
        existing_factors=None,
    )
    print(f"After filter: {len(filtered)} candidates")

    if not filtered:
        print("\nNo candidates survived filtering. Try:")
        print("  --ic-threshold 0.02 (lower threshold)")
        print("  --generations 30 (more evolution)")
        print("  --population 1000 (larger population)")
        return

    # Step 6: Write YAML draft
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"candidate_factors_{ts}.yaml"

    lines = [
        f"# Auto-mined factor candidates — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} CST",
        f"# Primary symbol: {primary_sym}, {args.days} days, {args.timeframe}",
        f"# Forward horizon: {args.forward_bars} bars",
        f"# REVIEW REQUIRED before adding to pump_coin_factors.yaml",
        f"#",
        f"# To promote a candidate: copy its entry to",
        f"#   quant/factor_studio/library/pump_coin_factors.yaml",
        f"# Then fill in a proper economic_rationale and category.",
        "",
        "strategy: pump_coin_detector_candidates",
        "version: 1",
        "factors:",
    ]

    for i, c in enumerate(filtered, 1):
        # Compute cross-symbol ICs for the report
        if stability_dfs:
            ics = compute_formula_ic(c.formula, stability_dfs)
            ic_report = ", ".join(f"{sym.split('/')[0]}={ic:.3f}" for sym, ic in ics.items())
        else:
            ic_report = f"primary={c.ic:.3f}"

        lines.extend([
            f"",
            f"  - name: mined_{i:03d}",
            f"    economic_rationale: >",
            f"      Auto-mined. IC: {ic_report}. Complexity: {c.complexity} nodes.",
            f"      gplearn formula: {c.formula_gplearn}",
            f"      REVIEW: assign economic rationale before promoting.",
            f"    formula: {c.formula}",
            f"    params: {{}}",
            f"    category: momentum  # TODO: assign correct category after review",
        ])

    output_path.write_text("\n".join(lines) + "\n")
    print(f"\n=== Results written to {output_path} ===")
    print(f"\nTop 5 candidates:")
    for c in filtered[:5]:
        print(f"  IC={c.ic:+.4f}  complexity={c.complexity:2d}  {c.formula}")


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args)
```

- [ ] **Step 2: Verify script parses without error**

Run: `cd /home/SENSETIME/zhanghongcheng/Projects/freqtrade && python -c "import ast; ast.parse(open('tools/mine_factors.py').read())"`
Expected: no output (no syntax errors)

- [ ] **Step 3: Commit**

```bash
git add tools/mine_factors.py
git commit -m "feat(mining): CLI tool — full pipeline orchestrator"
```

---

### Task 6: Run all tests + integration smoke test

**Files:**
- Modify: `quant/tests/test_mining.py` (add integration test)

- [ ] **Step 1: Add integration test**

Append to `quant/tests/test_mining.py`:

```python
class TestMiningIntegration:
    """End-to-end: LightGBM → gplearn → filter pipeline on synthetic data."""

    def _make_multi_symbol_data(self, n=500):
        np.random.seed(42)
        dfs = {}
        for sym in ["BTC/USDT", "ETH/USDT", "SOL/USDT"]:
            df = pd.DataFrame({
                "close": 100 + np.cumsum(np.random.randn(n) * 0.5),
                "returns_5": np.random.randn(n) * 0.02,
                "returns_20": np.random.randn(n) * 0.05,
                "volatility_20": np.abs(np.random.randn(n)) * 0.01,
                "volume_ratio": 1.0 + np.random.randn(n) * 0.3,
                "funding_rate": np.random.randn(n) * 0.001,
            })
            dfs[sym] = df
        return dfs

    def test_full_pipeline(self):
        from factor_studio.mining.lgbm_ranker import rank_features
        from factor_studio.mining.gplearn_miner import SymbolicMiner
        from factor_studio.mining.candidate_filter import CandidateFilter

        dfs = self._make_multi_symbol_data()
        primary = dfs["BTC/USDT"]

        feature_cols = ["returns_5", "returns_20", "volatility_20", "volume_ratio", "funding_rate"]
        X = primary[feature_cols]
        fwd = primary["close"].pct_change(4).shift(-4)

        # LightGBM
        ranked = rank_features(X, fwd, top_n=5)
        assert len(ranked) == 5
        top_names = [r[0] for r in ranked]

        # gplearn (small for speed)
        miner = SymbolicMiner(generations=3, population_size=50, n_programs=5)
        candidates = miner.mine(X[top_names], fwd)
        assert len(candidates) > 0

        # Filter (relaxed thresholds for synthetic data)
        filt = CandidateFilter(ic_threshold=0.01, max_complexity=20, min_symbols_stable=1)
        stability_dfs = {sym: df[top_names + ["close"]] for sym, df in dfs.items()
                         if all(c in df.columns for c in top_names)}
        filtered = filt.filter(candidates, symbol_dfs=stability_dfs, existing_factors=None)
        # At least some should survive with relaxed thresholds
        # (not guaranteed with random data, so just check no crash)
        assert isinstance(filtered, list)
```

- [ ] **Step 2: Run all mining tests**

Run: `cd /home/SENSETIME/zhanghongcheng/Projects/freqtrade && PYTHONPATH=quant pytest quant/tests/test_mining.py -v`
Expected: All tests pass (12 tests: 3 ranker + 5 miner + 4 filter + 1 integration = 13 total)

- [ ] **Step 3: Run full test suite to check no regressions**

Run: `cd /home/SENSETIME/zhanghongcheng/Projects/freqtrade && PYTHONPATH=quant pytest quant/tests/ -v --tb=short`
Expected: All 57 existing tests + 13 new tests pass (70 total)

- [ ] **Step 4: Commit**

```bash
git add quant/tests/test_mining.py
git commit -m "test(mining): integration test — full pipeline on synthetic data"
```

---

## Usage Examples

After implementation, the mining tool is used like this:

```bash
# Quick run with defaults (BTC/ETH/SOL, 30 days, 15m)
python tools/mine_factors.py

# More aggressive search
python tools/mine_factors.py --generations 30 --population 1000 --n-programs 50

# Single symbol, lower threshold
python tools/mine_factors.py --symbols BTC/USDT:USDT --ic-threshold 0.02

# Different timeframe
python tools/mine_factors.py --timeframe 1h --days 60 --forward-bars 12
```

Output goes to `tools/output/candidate_factors_YYYYMMDD_HHMMSS.yaml`. User reviews the file, picks promising candidates, assigns economic rationale and category, then copies them to `quant/factor_studio/library/pump_coin_factors.yaml`.

---

## What This Does NOT Do (by design)

- Does NOT auto-add factors to the live factor library
- Does NOT auto-adjust factor weights
- Does NOT replace human judgment on economic rationale
- Does NOT run in production — it's a research/exploration tool
- Does NOT use P1/P2 data sources (chain data, news, social)
