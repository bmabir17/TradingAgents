from datetime import datetime
from pathlib import Path

import pytz

from tradingagents.batch_runner import next_scheduled_run, parse_tickers
from tradingagents.reporting import (
    CombinedReportEntry,
    build_combined_daily_report,
    portfolio_decision_report_path,
    save_report_to_disk,
)


def test_parse_tickers_normalizes_and_deduplicates():
    assert parse_tickers(["aapl, tsla", "SPY", "aapl"]) == ["AAPL", "TSLA", "SPY"]


def test_next_scheduled_run_rolls_forward_after_run_time():
    tzinfo = pytz.timezone("America/New_York")
    now = tzinfo.localize(datetime(2026, 4, 30, 10, 15))

    next_run = next_scheduled_run(now, datetime.strptime("09:00", "%H:%M").time(), tzinfo)

    assert next_run == tzinfo.localize(datetime(2026, 5, 1, 9, 0))


def test_save_report_and_build_combined_daily_report(tmp_path: Path):
    final_state = {
        "market_report": "Market view",
        "sentiment_report": "Sentiment view",
        "news_report": "News view",
        "fundamentals_report": "Fundamentals view",
        "investment_debate_state": {
            "bull_history": "Bull case",
            "bear_history": "Bear case",
            "judge_decision": "Research manager decision",
        },
        "trader_investment_plan": "Trader plan",
        "risk_debate_state": {
            "aggressive_history": "Aggressive case",
            "conservative_history": "Conservative case",
            "neutral_history": "Neutral case",
            "judge_decision": "Portfolio decision",
        },
    }

    aapl_dir = tmp_path / "AAPL"
    aapl_report = save_report_to_disk(final_state, "AAPL", aapl_dir)
    assert aapl_report.exists()
    assert (aapl_dir / "1_analysts" / "market.md").read_text(encoding="utf-8") == "Market view"
    assert portfolio_decision_report_path(aapl_report) == aapl_dir / "5_portfolio" / "decision.md"

    combined_path = build_combined_daily_report(
        "2026-04-30",
        [
            CombinedReportEntry(
                ticker="AAPL",
                status="completed",
                decision="Overweight",
                report_file=aapl_report,
            ),
            CombinedReportEntry(
                ticker="TSLA",
                status="failed",
                error="RuntimeError: API timeout",
            ),
        ],
        tmp_path / "combined_report.md",
        language="English",
        reasoning_effort="high",
    )

    content = combined_path.read_text(encoding="utf-8")
    assert "| AAPL | completed | Overweight |" in content
    assert "| TSLA | failed | - | - |" in content
    assert "RuntimeError: API timeout" in content
    assert "Source report: `AAPL/5_portfolio/decision.md`" in content
    assert "Portfolio decision" in content
    assert "# Trading Analysis Report: AAPL" not in content
    assert "Market view" not in content
