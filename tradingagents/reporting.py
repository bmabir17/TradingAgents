from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from tradingagents.default_config import DEFAULT_CONFIG


def reports_root(config: Mapping[str, Any] | None = None) -> Path:
    """Return the root directory used for exported markdown reports."""
    active_config = config or DEFAULT_CONFIG
    return Path(active_config["results_dir"]).expanduser().resolve().parent / "reports"


def daily_reports_dir(
    analysis_date: str, config: Mapping[str, Any] | None = None
) -> Path:
    """Return the per-day directory used by the batch runner."""
    return reports_root(config) / "daily" / analysis_date


def default_report_save_path(
    ticker: str,
    config: Mapping[str, Any] | None = None,
    now: datetime | None = None,
) -> Path:
    """Return a user-writable default path for exported reports."""
    timestamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S")
    return reports_root(config) / f"{ticker}_{timestamp}"


def save_report_to_disk(
    final_state,
    ticker: str,
    save_path: Path,
    generated_at: datetime | None = None,
) -> Path:
    """Save a complete analysis report to disk with organized subfolders."""
    save_path.mkdir(parents=True, exist_ok=True)
    sections = []

    analysts_dir = save_path / "1_analysts"
    analyst_parts = []
    if final_state.get("market_report"):
        analysts_dir.mkdir(exist_ok=True)
        (analysts_dir / "market.md").write_text(
            final_state["market_report"], encoding="utf-8"
        )
        analyst_parts.append(("Market Analyst", final_state["market_report"]))
    if final_state.get("sentiment_report"):
        analysts_dir.mkdir(exist_ok=True)
        (analysts_dir / "sentiment.md").write_text(
            final_state["sentiment_report"], encoding="utf-8"
        )
        analyst_parts.append(("Social Analyst", final_state["sentiment_report"]))
    if final_state.get("news_report"):
        analysts_dir.mkdir(exist_ok=True)
        (analysts_dir / "news.md").write_text(
            final_state["news_report"], encoding="utf-8"
        )
        analyst_parts.append(("News Analyst", final_state["news_report"]))
    if final_state.get("fundamentals_report"):
        analysts_dir.mkdir(exist_ok=True)
        (analysts_dir / "fundamentals.md").write_text(
            final_state["fundamentals_report"], encoding="utf-8"
        )
        analyst_parts.append(
            ("Fundamentals Analyst", final_state["fundamentals_report"])
        )
    if analyst_parts:
        content = "\n\n".join(f"### {name}\n{text}" for name, text in analyst_parts)
        sections.append(f"## I. Analyst Team Reports\n\n{content}")

    if final_state.get("investment_debate_state"):
        research_dir = save_path / "2_research"
        debate = final_state["investment_debate_state"]
        research_parts = []
        if debate.get("bull_history"):
            research_dir.mkdir(exist_ok=True)
            (research_dir / "bull.md").write_text(
                debate["bull_history"], encoding="utf-8"
            )
            research_parts.append(("Bull Researcher", debate["bull_history"]))
        if debate.get("bear_history"):
            research_dir.mkdir(exist_ok=True)
            (research_dir / "bear.md").write_text(
                debate["bear_history"], encoding="utf-8"
            )
            research_parts.append(("Bear Researcher", debate["bear_history"]))
        if debate.get("judge_decision"):
            research_dir.mkdir(exist_ok=True)
            (research_dir / "manager.md").write_text(
                debate["judge_decision"], encoding="utf-8"
            )
            research_parts.append(("Research Manager", debate["judge_decision"]))
        if research_parts:
            content = "\n\n".join(f"### {name}\n{text}" for name, text in research_parts)
            sections.append(f"## II. Research Team Decision\n\n{content}")

    if final_state.get("trader_investment_plan"):
        trading_dir = save_path / "3_trading"
        trading_dir.mkdir(exist_ok=True)
        (trading_dir / "trader.md").write_text(
            final_state["trader_investment_plan"], encoding="utf-8"
        )
        sections.append(
            "## III. Trading Team Plan\n\n### Trader\n"
            f"{final_state['trader_investment_plan']}"
        )

    if final_state.get("risk_debate_state"):
        risk_dir = save_path / "4_risk"
        risk = final_state["risk_debate_state"]
        risk_parts = []
        if risk.get("aggressive_history"):
            risk_dir.mkdir(exist_ok=True)
            (risk_dir / "aggressive.md").write_text(
                risk["aggressive_history"], encoding="utf-8"
            )
            risk_parts.append(("Aggressive Analyst", risk["aggressive_history"]))
        if risk.get("conservative_history"):
            risk_dir.mkdir(exist_ok=True)
            (risk_dir / "conservative.md").write_text(
                risk["conservative_history"], encoding="utf-8"
            )
            risk_parts.append(("Conservative Analyst", risk["conservative_history"]))
        if risk.get("neutral_history"):
            risk_dir.mkdir(exist_ok=True)
            (risk_dir / "neutral.md").write_text(
                risk["neutral_history"], encoding="utf-8"
            )
            risk_parts.append(("Neutral Analyst", risk["neutral_history"]))
        if risk_parts:
            content = "\n\n".join(f"### {name}\n{text}" for name, text in risk_parts)
            sections.append(f"## IV. Risk Management Team Decision\n\n{content}")

        if risk.get("judge_decision"):
            portfolio_dir = save_path / "5_portfolio"
            portfolio_dir.mkdir(exist_ok=True)
            (portfolio_dir / "decision.md").write_text(
                risk["judge_decision"], encoding="utf-8"
            )
            sections.append(
                "## V. Portfolio Manager Decision\n\n### Portfolio Manager\n"
                f"{risk['judge_decision']}"
            )

    timestamp = (generated_at or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")
    header = f"# Trading Analysis Report: {ticker}\n\nGenerated: {timestamp}\n\n"
    report_file = save_path / "complete_report.md"
    report_file.write_text(header + "\n\n".join(sections), encoding="utf-8")
    return report_file


@dataclass(frozen=True)
class CombinedReportEntry:
    ticker: str
    status: str
    decision: str | None = None
    report_file: Path | None = None
    error: str | None = None


def portfolio_decision_report_path(report_file: Path | None) -> Path | None:
    """Return the saved Portfolio Manager decision file for a ticker report."""
    if report_file is None:
        return None
    decision_file = report_file.parent / "5_portfolio" / "decision.md"
    if decision_file.exists():
        return decision_file
    return None


def build_combined_daily_report(
    analysis_date: str,
    entries: Sequence[CombinedReportEntry],
    output_path: Path,
    *,
    language: str = "English",
    reasoning_effort: str | None = None,
    generated_at: datetime | None = None,
) -> Path:
    """Write a combined markdown report that includes all per-ticker reports."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = (generated_at or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")

    lines = [
        f"# TradingAgents Daily Report: {analysis_date}",
        "",
        f"Generated: {timestamp}",
        f"Output language: {language}",
    ]
    if reasoning_effort:
        lines.append(f"Reasoning effort: {reasoning_effort}")

    lines.extend(
        [
            "",
            "## Run Summary",
            "",
            "| Ticker | Status | Decision | Report |",
            "| --- | --- | --- | --- |",
        ]
    )

    for entry in entries:
        report_ref = "-"
        decision_file = portfolio_decision_report_path(entry.report_file)
        if decision_file is not None:
            try:
                report_ref = f"`{decision_file.relative_to(output_path.parent).as_posix()}`"
            except ValueError:
                report_ref = f"`{decision_file}`"
        elif entry.report_file is not None:
            try:
                report_ref = f"`{entry.report_file.relative_to(output_path.parent).as_posix()}`"
            except ValueError:
                report_ref = f"`{entry.report_file}`"
        lines.append(
            f"| {entry.ticker} | {entry.status} | {entry.decision or '-'} | {report_ref} |"
        )

    failures = [entry for entry in entries if entry.status != "completed"]
    if failures:
        lines.extend(["", "## Failures", ""])
        for entry in failures:
            lines.append(f"### {entry.ticker}")
            lines.append(entry.error or "Unknown error")
            lines.append("")

    completed = [
        entry for entry in entries if entry.status == "completed" and entry.report_file
    ]
    if completed:
        lines.extend(["", "## Portfolio Manager Decisions", ""])
        for entry in completed:
            assert entry.report_file is not None
            decision_file = portfolio_decision_report_path(entry.report_file)
            lines.append(f"### {entry.ticker}")
            if decision_file is not None:
                try:
                    relative_path = decision_file.relative_to(output_path.parent).as_posix()
                except ValueError:
                    relative_path = str(decision_file)
                lines.append(f"Source report: `{relative_path}`")
            else:
                lines.append("Source report: `_Portfolio decision file missing._`")
            lines.append("")
            content_path = decision_file or entry.report_file
            content = content_path.read_text(encoding="utf-8").strip()
            lines.append(content if content else "_Report file is empty._")
            lines.extend(["", "---", ""])

        if lines[-2:] == ["---", ""]:
            lines = lines[:-2]

    output_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return output_path
