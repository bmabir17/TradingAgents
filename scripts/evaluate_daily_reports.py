from __future__ import annotations

import argparse
import csv
import os
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable

import pandas as pd
import yfinance as yf


RATING_EXPOSURES: dict[str, float] = {
    "Sell": 0.0,
    "Underweight": 0.5,
    "Hold": 1.0,
    "Overweight": 1.5,
    "Buy": 2.0,
}

RUN_SUMMARY_ROW_RE = re.compile(
    r"^\|\s*(?P<ticker>[^|]+?)\s*\|\s*(?P<status>[^|]+?)\s*\|\s*(?P<decision>[^|]+?)\s*\|\s*(?P<report>[^|]+?)\s*\|$"
)


@dataclass(frozen=True)
class ReportDecision:
    report_date: str
    ticker: str
    run_status: str
    rating: str | None
    report_path: str | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate TradingAgents daily report decisions against realised market "
            "moves over a fixed trading-day horizon."
        )
    )
    parser.add_argument(
        "--reports-dir",
        default="reports/daily",
        help="Directory containing dated daily report folders.",
    )
    parser.add_argument(
        "--as-of",
        default=date.today().isoformat(),
        help="Evaluation cutoff date in YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=5,
        help="Maximum number of trading days to evaluate after each report date.",
    )
    parser.add_argument(
        "--csv-out",
        default=None,
        help="Optional path to write the detailed CSV output.",
    )
    parser.add_argument(
        "--md-out",
        default=None,
        help="Optional path to write the markdown summary.",
    )
    parser.add_argument(
        "--skip-visuals",
        action="store_true",
        help="Skip generating chart/dashboard artifacts and linking them in markdown output.",
    )
    parser.add_argument(
        "--base-portfolio-usd",
        type=float,
        default=1000.0,
        help="Reference portfolio size in USD used to convert returns into dollar P/L.",
    )
    return parser.parse_args()


def iter_combined_reports(reports_dir: Path) -> Iterable[Path]:
    for child in sorted(reports_dir.iterdir()):
        if child.is_dir():
            combined = child / "combined_report.md"
            if combined.exists():
                yield combined


def parse_run_summary(report_file: Path) -> list[ReportDecision]:
    lines = report_file.read_text(encoding="utf-8", errors="replace").splitlines()
    in_run_summary = False
    decisions: list[ReportDecision] = []

    for line in lines:
        if line.startswith("## Run Summary"):
            in_run_summary = True
            continue
        if in_run_summary and line.startswith("## "):
            break
        if not in_run_summary:
            continue

        match = RUN_SUMMARY_ROW_RE.match(line.strip())
        if not match:
            continue

        ticker = match.group("ticker").strip()
        status = match.group("status").strip()
        if ticker == "Ticker" or ticker == "---" or status == "---":
            continue

        decision = match.group("decision").strip()
        report_path = match.group("report").strip()
        if report_path == "-" or report_path == "":
            report_path = None
        if decision == "-" or decision == "":
            decision = None

        decisions.append(
            ReportDecision(
                report_date=report_file.parent.name,
                ticker=ticker,
                run_status=status,
                rating=decision,
                report_path=report_path,
            )
        )

    return decisions


def fetch_close_series(ticker: str, start_date: str, as_of_date: str) -> pd.Series:
    # yfinance treats end as exclusive, so add one day to include the cutoff date.
    end_date = (datetime.strptime(as_of_date, "%Y-%m-%d").date() + timedelta(days=1)).isoformat()
    history = yf.Ticker(ticker).history(start=start_date, end=end_date)
    if history.empty or "Close" not in history:
        return pd.Series(dtype="float64")
    return history["Close"].dropna()


def fmt_pct(value: float | None) -> str:
    if value is None or value == "" or pd.isna(value):
        return ""
    return f"{value * 100:.2f}%"


def fmt_float(value: float | None) -> str:
    if value is None or value == "" or pd.isna(value):
        return ""
    return f"{value:.2f}"


def fmt_usd(value: float | None) -> str:
    if value is None or value == "" or pd.isna(value):
        return ""
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.2f}"


def evaluate_decision(
    decision: ReportDecision,
    price_map: dict[str, pd.Series],
    horizon: int,
    base_portfolio_usd: float,
) -> dict[str, object]:
    row: dict[str, object] = {
        "report_date": decision.report_date,
        "ticker": decision.ticker,
        "run_status": decision.run_status,
        "rating": decision.rating or "",
        "report_path": decision.report_path or "",
        "entry_date": "",
        "exit_date": "",
        "holding_days_used": None,
        "entry_close": None,
        "exit_close": None,
        "stock_return_pct": None,
        "spy_return_pct": None,
        "alpha_pct": None,
        "exposure_x": None,
        "base_portfolio_usd": base_portfolio_usd,
        "position_notional_usd": None,
        "stock_pl_usd": None,
        "strategy_pl_usd": None,
        "edge_vs_hold_usd": None,
        "strategy_return_pct": None,
        "edge_vs_hold_pct": None,
        "outcome_status": "",
    }

    if decision.run_status != "completed" or not decision.rating:
        row["outcome_status"] = "report_failed"
        return row

    if decision.rating not in RATING_EXPOSURES:
        row["outcome_status"] = "unsupported_rating"
        return row

    stock_prices = price_map.get(decision.ticker, pd.Series(dtype="float64"))
    spy_prices = price_map.get("SPY", pd.Series(dtype="float64"))
    trade_day = datetime.strptime(decision.report_date, "%Y-%m-%d").date()

    stock_window = stock_prices[stock_prices.index.date >= trade_day]
    spy_window = spy_prices[spy_prices.index.date >= trade_day]

    if len(stock_window) < 2 or len(spy_window) < 2:
        row["outcome_status"] = "pending_price_data"
        return row

    actual_days = min(horizon, len(stock_window) - 1, len(spy_window) - 1)
    exposure = RATING_EXPOSURES[decision.rating]

    entry_close = float(stock_window.iloc[0])
    exit_close = float(stock_window.iloc[actual_days])
    spy_entry = float(spy_window.iloc[0])
    spy_exit = float(spy_window.iloc[actual_days])

    stock_return = (exit_close - entry_close) / entry_close
    spy_return = (spy_exit - spy_entry) / spy_entry
    alpha = stock_return - spy_return
    strategy_return = exposure * stock_return
    edge_vs_hold = strategy_return - stock_return
    position_notional_usd = base_portfolio_usd * exposure
    stock_pl_usd = base_portfolio_usd * stock_return
    strategy_pl_usd = base_portfolio_usd * strategy_return
    edge_vs_hold_usd = strategy_pl_usd - stock_pl_usd

    row.update(
        {
            "entry_date": stock_window.index[0].date().isoformat(),
            "exit_date": stock_window.index[actual_days].date().isoformat(),
            "holding_days_used": actual_days,
            "entry_close": entry_close,
            "exit_close": exit_close,
            "stock_return_pct": stock_return,
            "spy_return_pct": spy_return,
            "alpha_pct": alpha,
            "exposure_x": exposure,
            "position_notional_usd": position_notional_usd,
            "stock_pl_usd": stock_pl_usd,
            "strategy_pl_usd": strategy_pl_usd,
            "edge_vs_hold_usd": edge_vs_hold_usd,
            "strategy_return_pct": strategy_return,
            "edge_vs_hold_pct": edge_vs_hold,
            "outcome_status": "full_horizon" if actual_days == horizon else "partial_horizon",
        }
    )
    return row


def write_csv(rows: list[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarise(rows: list[dict[str, object]]) -> dict[str, object]:
    completed_rows = [r for r in rows if r["outcome_status"] in {"full_horizon", "partial_horizon"}]
    pending_rows = [r for r in rows if r["outcome_status"] == "pending_price_data"]
    failed_rows = [r for r in rows if r["outcome_status"] == "report_failed"]

    summary: dict[str, object] = {
        "total_rows": len(rows),
        "evaluated_rows": len(completed_rows),
        "pending_rows": len(pending_rows),
        "failed_rows": len(failed_rows),
        "base_portfolio_usd": None,
        "total_stock_pl_usd": None,
        "total_strategy_pl_usd": None,
        "total_edge_vs_hold_usd": None,
        "avg_stock_pl_usd": None,
        "avg_strategy_pl_usd": None,
        "avg_edge_vs_hold_usd": None,
        "avg_stock_return_pct": None,
        "avg_strategy_return_pct": None,
        "avg_edge_vs_hold_pct": None,
        "ticker_summary": [],
    }

    if completed_rows:
        completed_df = pd.DataFrame(completed_rows)
        summary["base_portfolio_usd"] = float(completed_df["base_portfolio_usd"].iloc[0])
        summary["total_stock_pl_usd"] = float(completed_df["stock_pl_usd"].sum())
        summary["total_strategy_pl_usd"] = float(completed_df["strategy_pl_usd"].sum())
        summary["total_edge_vs_hold_usd"] = float(completed_df["edge_vs_hold_usd"].sum())
        summary["avg_stock_pl_usd"] = float(completed_df["stock_pl_usd"].mean())
        summary["avg_strategy_pl_usd"] = float(completed_df["strategy_pl_usd"].mean())
        summary["avg_edge_vs_hold_usd"] = float(completed_df["edge_vs_hold_usd"].mean())
        summary["avg_stock_return_pct"] = float(completed_df["stock_return_pct"].mean())
        summary["avg_strategy_return_pct"] = float(completed_df["strategy_return_pct"].mean())
        summary["avg_edge_vs_hold_pct"] = float(completed_df["edge_vs_hold_pct"].mean())

        grouped = completed_df.groupby("ticker", sort=True)
        ticker_rows: list[dict[str, object]] = []
        for ticker, group in grouped:
            ticker_rows.append(
                {
                    "ticker": ticker,
                    "count": int(len(group)),
                    "total_stock_pl_usd": float(group["stock_pl_usd"].sum()),
                    "total_strategy_pl_usd": float(group["strategy_pl_usd"].sum()),
                    "total_edge_vs_hold_usd": float(group["edge_vs_hold_usd"].sum()),
                    "avg_stock_pl_usd": float(group["stock_pl_usd"].mean()),
                    "avg_strategy_pl_usd": float(group["strategy_pl_usd"].mean()),
                    "avg_edge_vs_hold_usd": float(group["edge_vs_hold_usd"].mean()),
                    "avg_stock_return_pct": float(group["stock_return_pct"].mean()),
                    "avg_strategy_return_pct": float(group["strategy_return_pct"].mean()),
                    "avg_edge_vs_hold_pct": float(group["edge_vs_hold_pct"].mean()),
                }
            )
        summary["ticker_summary"] = ticker_rows

    return summary


def build_markdown(
    rows: list[dict[str, object]],
    summary: dict[str, object],
    reports_dir: Path,
    as_of_date: str,
    horizon: int,
    base_portfolio_usd: float,
    visuals_section: str = "",
) -> str:
    lines: list[str] = []
    lines.append("# Daily Report Evaluation")
    lines.append("")
    lines.append(f"- Reports directory: `{reports_dir}`")
    lines.append(f"- As of: `{as_of_date}`")
    lines.append(f"- Max holding window: `{horizon}` trading days")
    lines.append(f"- Base portfolio per report row: `{fmt_usd(base_portfolio_usd)}`")
    lines.append(
        "- Exposure model: `Sell=0.0x`, `Underweight=0.5x`, `Hold=1.0x`, "
        "`Overweight=1.5x`, `Buy=2.0x`"
    )
    lines.append(
        "- Interpretation: dollar P/L assumes each report row is an independent "
        f"`{fmt_usd(base_portfolio_usd)}` reference trade; `Buy` and `Overweight` "
        "therefore imply larger notional exposure than `Hold`."
    )
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(f"- Total report rows: {summary['total_rows']}")
    lines.append(f"- Evaluated rows: {summary['evaluated_rows']}")
    lines.append(f"- Pending price rows: {summary['pending_rows']}")
    lines.append(f"- Failed report rows: {summary['failed_rows']}")
    lines.append(f"- Total hold-equivalent P/L: {fmt_usd(summary['total_stock_pl_usd'])}")
    lines.append(f"- Total strategy P/L: {fmt_usd(summary['total_strategy_pl_usd'])}")
    lines.append(f"- Total edge vs hold: {fmt_usd(summary['total_edge_vs_hold_usd'])}")
    lines.append(f"- Avg hold-equivalent P/L per row: {fmt_usd(summary['avg_stock_pl_usd'])}")
    lines.append(f"- Avg strategy P/L per row: {fmt_usd(summary['avg_strategy_pl_usd'])}")
    lines.append(f"- Avg edge vs hold per row: {fmt_usd(summary['avg_edge_vs_hold_usd'])}")
    lines.append("")

    if visuals_section:
        lines.append(visuals_section.rstrip())
        lines.append("")

    ticker_summary = summary.get("ticker_summary", [])
    if ticker_summary:
        lines.append("## By Ticker")
        lines.append("")
        lines.append(
            "| Ticker | Count | Total Strategy P/L | Total Edge vs Hold | Avg Strategy P/L | Avg Edge vs Hold |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        for ticker_row in ticker_summary:
            lines.append(
                "| {ticker} | {count} | {total_strategy} | {total_edge} | {avg_strategy} | {avg_edge} |".format(
                    ticker=ticker_row["ticker"],
                    count=ticker_row["count"],
                    total_strategy=fmt_usd(ticker_row["total_strategy_pl_usd"]),
                    total_edge=fmt_usd(ticker_row["total_edge_vs_hold_usd"]),
                    avg_strategy=fmt_usd(ticker_row["avg_strategy_pl_usd"]),
                    avg_edge=fmt_usd(ticker_row["avg_edge_vs_hold_usd"]),
                )
            )
        lines.append("")

    lines.append("## Detailed Results")
    lines.append("")
    lines.append(
        "| Date | Ticker | Rating | Notional | Entry | Exit | Days | Hold P/L | Strategy P/L | "
        "Edge vs Hold | Stock Return | Alpha vs SPY | Status |"
    )
    lines.append("| --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")

    for row in rows:
        lines.append(
            "| {report_date} | {ticker} | {rating} | {notional} | {entry_date} | {exit_date} | {days} | "
            "{stock_pl} | {strategy_pl} | {edge_pl} | {stock} | {alpha} | {status} |".format(
                report_date=row["report_date"],
                ticker=row["ticker"],
                rating=row["rating"] or "-",
                notional=fmt_usd(row["position_notional_usd"]) or "-",
                entry_date=row["entry_date"] or "-",
                exit_date=row["exit_date"] or "-",
                days=row["holding_days_used"] if row["holding_days_used"] is not None else "-",
                stock_pl=fmt_usd(row["stock_pl_usd"]) or "-",
                strategy_pl=fmt_usd(row["strategy_pl_usd"]) or "-",
                edge_pl=fmt_usd(row["edge_vs_hold_usd"]) or "-",
                stock=fmt_pct(row["stock_return_pct"]) or "-",
                alpha=fmt_pct(row["alpha_pct"]) or "-",
                status=row["outcome_status"],
            )
        )

    return "\n".join(lines) + "\n"


def relative_markdown_path(target: Path, base_dir: Path) -> str:
    return Path(os.path.relpath(target, start=base_dir)).as_posix()


def build_visuals_section(md_out_path: Path, visuals: object) -> str:
    dashboard_rel = relative_markdown_path(visuals.dashboard_path, md_out_path.parent)
    ticker_rel = relative_markdown_path(visuals.ticker_chart_path, md_out_path.parent)
    edge_rel = relative_markdown_path(visuals.edge_chart_path, md_out_path.parent)
    rating_rel = relative_markdown_path(visuals.rating_chart_path, md_out_path.parent)

    lines = [
        "## Visuals",
        "",
        f"Open the interactive dashboard: [{visuals.dashboard_path.name}]({dashboard_rel})",
        "",
        "### Average Return by Ticker",
        "",
        f"![Average return by ticker]({ticker_rel})",
        "",
        "### Edge vs Hold by Report Date",
        "",
        f"![Edge vs hold by report date]({edge_rel})",
        "",
        "### Average Edge vs Hold by Rating",
        "",
        f"![Average edge vs hold by rating]({rating_rel})",
    ]
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    reports_dir = Path(args.reports_dir)
    if not reports_dir.exists():
        raise SystemExit(f"Reports directory not found: {reports_dir}")

    decisions: list[ReportDecision] = []
    for combined_report in iter_combined_reports(reports_dir):
        decisions.extend(parse_run_summary(combined_report))

    if not decisions:
        raise SystemExit(f"No combined reports found under {reports_dir}")

    tickers = sorted({decision.ticker for decision in decisions if decision.ticker})
    first_date = min(decision.report_date for decision in decisions)
    price_map: dict[str, pd.Series] = {}
    for ticker in sorted(set(tickers + ["SPY"])):
        price_map[ticker] = fetch_close_series(ticker, first_date, args.as_of)

    rows = [
        evaluate_decision(decision, price_map, args.horizon, args.base_portfolio_usd)
        for decision in decisions
    ]
    summary = summarise(rows)

    csv_output_path: Path | None = Path(args.csv_out) if args.csv_out else None
    md_output_path: Path | None = Path(args.md_out) if args.md_out else None
    visuals_section = ""

    if (md_output_path or csv_output_path) and not args.skip_visuals:
        if csv_output_path is None:
            if md_output_path is not None:
                csv_output_path = md_output_path.with_suffix(".csv")
            else:
                csv_output_path = reports_dir / "_evaluation" / f"report_evaluation_{args.as_of}.csv"
        write_csv(rows, csv_output_path)

        try:
            from plot_report_evaluation import generate_visuals
        except ImportError:
            from scripts.plot_report_evaluation import generate_visuals

        visuals = generate_visuals(csv_output_path, out_dir=csv_output_path.parent, verbose=True)
        if md_output_path is not None:
            visuals_section = build_visuals_section(md_output_path, visuals)
    elif csv_output_path is not None:
        write_csv(rows, csv_output_path)

    markdown = build_markdown(
        rows,
        summary,
        reports_dir,
        args.as_of,
        args.horizon,
        args.base_portfolio_usd,
        visuals_section=visuals_section,
    )

    if md_output_path:
        md_output_path.parent.mkdir(parents=True, exist_ok=True)
        md_output_path.write_text(markdown, encoding="utf-8")

    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
