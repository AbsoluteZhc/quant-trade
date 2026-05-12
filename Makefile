.PHONY: dev research live test clean

dev:
	PYTHONPATH=quant python -c "print('Dev mode: run data pulls + backtest')"

research:
	PYTHONPATH=quant python -c "print('Research mode: backfill + hyperopt')"

live:
	PYTHONPATH=quant python -c "print('Live mode: real-time signals')"

test:
	PYTHONPATH=quant pytest quant/tests/ -v

clean:
	find quant/data -name "*.parquet" -delete 2>/dev/null || true
