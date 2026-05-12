"""tests/test_validator.py"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from data_hub.pipeline.validator import Validator
from tests.test_cleaner import make_row


def test_validator_passes_clean_data():
    rows = [make_row(i, 50000 + i * 100) for i in range(10)]
    v = Validator({})
    result = v.validate(rows)
    assert result["status"] == "pass"


def test_validator_detects_bad_ohlc():
    row = make_row(0, 50000)
    row.high = 100  # high < open
    v = Validator({})
    result = v.validate([row])
    assert result["status"] == "warn"
