.PHONY: dev research live test test-e2e test-freqtrade backtest walkforward clean paper-signals paper-trade paper-report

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

test-freqtrade:
	conda run -n freqtrade pytest quant/tests/test_freqtrade_backtest.py -v -m slow -s

walkforward:
	PYTHONPATH=quant python -m factor_studio.backtest.walk_forward --help 2>/dev/null || \
		echo "Use WalkForwardBacktester from Python; no CLI yet."

backtest:
	conda run -n freqtrade freqtrade backtesting \
		--config quant/trading/config/freqtrade_config.json \
		--strategy SignalReceiver \
		--timerange 20260401-20260501

clean:
	find quant/data -name "*.parquet" -delete 2>/dev/null || true

paper-signals:
	conda run -n freqtrade python tools/paper_trader.py --once

paper-trade:
	conda run -n freqtrade freqtrade trade \
		--dry-run \
		--config quant/trading/config/freqtrade_config_futures.json \
		--strategy SignalReceiver

paper-report:
	conda run -n freqtrade python tools/paper_report.py
