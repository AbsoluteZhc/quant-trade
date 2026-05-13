# freqtrade Installation (Phase 2)

freqtrade pins Python 3.11 / 3.12. Our base anaconda is 3.13. Run freqtrade in an isolated env.

## One-time setup

```bash
conda create -y -n freqtrade python=3.11
conda activate freqtrade
pip install -r requirements-phase2.txt
freqtrade --version  # expect the version pinned in requirements-phase2.txt
```

## Daily use

```bash
conda activate freqtrade
make test-freqtrade    # runs Task 10 backtest smoke test
```

## Troubleshooting

- `ta-lib` build fails: `conda install -c conda-forge ta-lib` before `pip install -r`.
- `ccxt` version conflict: pin is deliberate, don't upgrade without regenerating Phase 1 integration tests.
