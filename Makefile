.PHONY: dev research live test test-e2e clean

dev:
	PYTHONPATH=quant python -c "print('Dev mode: run data pulls + backtest')"

research:
	PYTHONPATH=quant python -c "print('Research mode: backfill + hyperopt')"

live:
	PYTHONPATH=quant python -c "print('Live mode: real-time signals')"

test:
	PYTHONPATH=quant pytest quant/tests/ -v -m "not slow"

test-e2e:
	PYTHONPATH=quant pytest quant/tests/test_e2e_backtest.py -v -m slow -s

clean:
	find quant/data -name "*.parquet" -delete 2>/dev/null || true
