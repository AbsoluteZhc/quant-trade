"""factor_studio/library/loader.py"""
import os
import yaml
from contracts import FactorDefinition


class FactorLoader:
    def __init__(self, library_dir: str = None):
        if library_dir is None:
            library_dir = os.path.dirname(os.path.abspath(__file__))
        self.library_dir = library_dir

    def load(self, strategy_name: str) -> list[FactorDefinition]:
        """Load factor definitions from YAML file for a strategy.

        Supports param_grid auto-expansion: templates with param_grid
        are expanded into multiple FactorDefinitions, one per parameter
        combination. See _expand_param_grid for details.
        """
        path = os.path.join(self.library_dir, f"{strategy_name}.yaml")
        try:
            with open(path) as f:
                data = yaml.safe_load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"Strategy file not found: {path}")

        expanded = []
        for item in data["factors"]:
            expanded.extend(self._expand_param_grid(item))

        return [
            FactorDefinition(
                name=item["name"],
                economic_rationale=item["economic_rationale"],
                formula=item["formula"],
                params=item.get("params", {}),
                category=item["category"],
            )
            for item in expanded
        ]

    def _expand_param_grid(self, template: dict) -> list[dict]:
        """Expand a factor template with param_grid into multiple factor dicts.

        A template like:
            name: f_roc_{window}
            formula: returns_{window}
            param_grid:
              window: [5, 10, 20, 30, 60]

        Expands to 5 items with names f_roc_5, f_roc_10, etc.
        {key} placeholders in name, formula, and economic_rationale are
        substituted with each param combination's values.
        """
        param_grid = template.get("param_grid", {})
        if not param_grid:
            return [template]

        keys = list(param_grid.keys())
        values = list(param_grid.values())
        import itertools
        results = []
        for combo in itertools.product(*values):
            params = dict(zip(keys, combo))
            item = dict(template)
            item.pop("param_grid", None)
            for field in ("name", "formula", "economic_rationale"):
                if field in item and isinstance(item[field], str):
                    item[field] = item[field].format(**params)
            existing_params = item.get("params", {}) or {}
            merged_params = {**existing_params, **params}
            item["params"] = merged_params
            results.append(item)
        return results

    def validate(self, factors: list[FactorDefinition]) -> list[str]:
        """Validate factor definitions. Returns list of errors (empty = valid)."""
        errors = []
        names = set()
        valid_categories = {
            "momentum", "mean_reversion", "volume", "volatility",
            "derivatives", "on_chain", "sentiment", "fundamental",
            "kbar_pattern", "oscillator", "correlation",
        }
        for f in factors:
            if not f.name:
                errors.append("Factor has empty name")
                continue
            if f.name in names:
                errors.append(f"Duplicate factor name: {f.name}")
            names.add(f.name)
            if not f.economic_rationale.strip():
                errors.append(f"Factor '{f.name}' has empty economic rationale")
            if f.category not in valid_categories:
                errors.append(f"Factor '{f.name}' has invalid category: {f.category}")
        return errors
