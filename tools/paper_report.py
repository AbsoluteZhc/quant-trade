"""tools/paper_report.py — Daily paper trading PnL report.

Reads freqtrade's dry_run trade log from user_data/tradesv3.dryrun.sqlite
and prints a summary of recent virtual trades.

Usage:
  python tools/paper_report.py            # last 1 day
  python tools/paper_report.py --days 7   # last 7 days
"""
import argparse
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

CST = ZoneInfo("Asia/Shanghai")
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def find_dryrun_db() -> Path | None:
    candidates = [
        PROJECT_ROOT / "user_data" / "tradesv3.dryrun.sqlite",
        PROJECT_ROOT / "user_data" / "tradesv3.sqlite",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def load_trades(db_path: Path, since_days: int = 1) -> list[dict]:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    cutoff = (datetime.now(timezone.utc) - timedelta(days=since_days)).isoformat()
    rows = conn.execute("""
        SELECT pair, open_date, close_date, open_rate, close_rate,
               profit_abs, profit_ratio, stake_amount, is_open,
               enter_tag, exit_reason
        FROM trades
        WHERE close_date >= ? AND is_open = 0
        ORDER BY close_date DESC
    """, (cutoff,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def load_open_trades(db_path: Path) -> list[dict]:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    rows = conn.execute("""
        SELECT pair, open_date, open_rate, stake_amount, enter_tag
        FROM trades WHERE is_open = 1
        ORDER BY open_date DESC
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def print_report(trades: list[dict], open_trades: list[dict], since_days: int) -> None:
    sep = "=" * 64
    now_cst = datetime.now(CST)
    print(f"\n{sep}")
    print(f"  Paper Trading Report — 最近 {since_days} 天")
    print(f"  生成时间: {now_cst.strftime('%Y-%m-%d %H:%M:%S')} CST")
    print(sep)

    if not trades and not open_trades:
        print("  暂无交易记录。")
        print(f"  确认 freqtrade --dry-run 正在运行。")
        print(sep)
        return

    # Closed trade stats
    if trades:
        total_pnl = sum(t["profit_abs"] for t in trades)
        win_trades = [t for t in trades if t["profit_abs"] > 0]
        loss_trades = [t for t in trades if t["profit_abs"] <= 0]
        win_rate = len(win_trades) / len(trades) * 100

        print(f"\n  已平仓交易: {len(trades)} 笔")
        print(f"  胜率:       {win_rate:.1f}%  ({len(win_trades)}胜 / {len(loss_trades)}负)")
        print(f"  总虚拟PnL:  {total_pnl:+.4f} USDT")
        if win_trades:
            avg_win = sum(t["profit_abs"] for t in win_trades) / len(win_trades)
            print(f"  平均盈利:   {avg_win:+.4f} USDT")
        if loss_trades:
            avg_loss = sum(t["profit_abs"] for t in loss_trades) / len(loss_trades)
            print(f"  平均亏损:   {avg_loss:+.4f} USDT")

        print(f"\n  最近 5 笔已平仓:")
        print(f"  {'交易对':<16} {'方向':<6} {'开仓价':>10} {'平仓价':>10} {'PnL':>10}  平仓原因")
        print(f"  {'-'*16} {'-'*6} {'-'*10} {'-'*10} {'-'*10}  {'-'*12}")
        for t in trades[:5]:
            direction = "SHORT" if "short" in (t.get("enter_tag") or "") else "LONG"
            pnl = t["profit_abs"]
            print(f"  {t['pair']:<16} {direction:<6} {t['open_rate']:>10.2f} "
                  f"{t['close_rate']:>10.2f} {pnl:>+10.4f}  "
                  f"{t.get('exit_reason', '—')}")
    else:
        print("\n  暂无已平仓交易。")

    # Open trades
    if open_trades:
        print(f"\n  当前持仓: {len(open_trades)} 笔")
        for t in open_trades:
            direction = "SHORT" if "short" in (t.get("enter_tag") or "") else "LONG"
            open_dt = t["open_date"]
            print(f"    {t['pair']:<16} {direction:<6} 开仓价={t['open_rate']:.2f}  "
                  f"金额={t['stake_amount']:.2f}  开仓时间={open_dt}")

    print(sep)


def main():
    parser = argparse.ArgumentParser(description="Paper trading daily report")
    parser.add_argument("--days", type=int, default=1, help="Report last N days")
    args = parser.parse_args()

    db = find_dryrun_db()
    if db is None:
        print("ERROR: freqtrade dry_run 数据库未找到。")
        print("确认 freqtrade 已以 --dry-run 模式运行过。")
        print(f"期望路径: {PROJECT_ROOT / 'user_data' / 'tradesv3.dryrun.sqlite'}")
        sys.exit(1)

    print(f"数据库: {db}")
    trades = load_trades(db, since_days=args.days)
    open_trades = load_open_trades(db)
    print_report(trades, open_trades, since_days=args.days)


if __name__ == "__main__":
    main()
