"""factor_studio/backtest/replay_writer.py — write historical signals as freqtrade-compatible JSONL.

Output naming: timestamped files (signals_YYYYMMDD_HHMMSS.jsonl) so multiple runs
can coexist. Caller receives the actual path written.
"""
import json
from datetime import datetime
from pathlib import Path
from contracts import Signal


def write_signals_jsonl(
    signals: list[Signal],
    out_dir: "Path | str",
) -> "tuple[Path, Path]":
    """Write signals to a timestamped JSONL file + matching .ready flag.

    Returns (jsonl_path, ready_path).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"signals_{ts}.jsonl"
    ready_path = out_dir / f"signals_{ts}.ready"
    with open(out_path, "w") as f:
        for s in signals:
            f.write(json.dumps(s.to_json(), default=str) + "\n")
    ready_path.write_text("ok")
    return out_path, ready_path
