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
    for i in sorted(range(len(feature_names)), reverse=True):
        expr = expr.replace(f"X{i}", feature_names[i])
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
        parsimony_coefficient: float = 0.005,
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
