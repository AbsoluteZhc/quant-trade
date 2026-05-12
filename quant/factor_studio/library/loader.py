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
        """Load factor definitions from YAML file for a strategy."""
        path = os.path.join(self.library_dir, f"{strategy_name}.yaml")
        try:
            with open(path) as f:
                data = yaml.safe_load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"Strategy file not found: {path}")
        return [
            FactorDefinition(
                name=item["name"],
                economic_rationale=item["economic_rationale"],
                formula=item["formula"],
                params=item.get("params", {}),
                category=item["category"],
            )
            for item in data["factors"]
        ]

    def validate(self, factors: list[FactorDefinition]) -> list[str]:
        """Validate factor definitions. Returns list of errors (empty = valid)."""
        errors = []
        names = set()
        valid_categories = {
            "momentum", "mean_reversion", "volume", "volatility",
            "derivatives", "on_chain", "sentiment", "fundamental"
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
