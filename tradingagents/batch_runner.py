from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import asdict, dataclass
from datetime import date, datetime, time as dtime, timedelta
from pathlib import Path
from typing import Any, Mapping, Sequence

import pytz
from dotenv import load_dotenv

load_dotenv()
load_dotenv(".env.enterprise", override=False)

from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.reporting import (
    CombinedReportEntry,
    build_combined_daily_report,
    daily_reports_dir,
    save_report_to_disk,
)

LOGGER = logging.getLogger("tradingagents.batch_runner")
DEFAULT_TICKERS = ["AAPL", "TSLA", "SPY"]
ALL_ANALYSTS = ["market", "social", "news", "fundamentals"]


@dataclass
class BatchRunResult:
    ticker: str
    status: str
    decision: str | None = None
    report_dir: str | None = None
    report_file: str | None = None
    error: str | None = None
    started_at: str | None = None
    finished_at: str | None = None


def parse_tickers(raw: str | Sequence[str] | None) -> list[str]:
    """Normalize comma- or space-separated tickers into a unique ordered list."""
    if raw is None:
        values: list[str] = list(DEFAULT_TICKERS)
    elif isinstance(raw, str):
        values = [raw]
    else:
        values = list(raw)

    normalized = []
    seen = set()
    for value in values:
        for part in str(value).split(","):
            ticker = part.strip().upper()
            if not ticker or ticker in seen:
                continue
            normalized.append(ticker)
            seen.add(ticker)

    return normalized or list(DEFAULT_TICKERS)


def parse_run_time(value: str) -> dtime:
    """Parse HH:MM into a time object."""
    return datetime.strptime(value, "%H:%M").time()


def resolve_timezone(name: str | None):
    """Resolve an IANA timezone name, defaulting to UTC inside containers."""
    if name:
        return pytz.timezone(name)
    fallback = os.getenv("TZ")
    if fallback:
        return pytz.timezone(fallback)
    return pytz.UTC


def localize_datetime(day: date, run_time: dtime, tzinfo) -> datetime:
    """Create a timezone-aware datetime from a date and time."""
    naive = datetime.combine(day, run_time)
    if hasattr(tzinfo, "localize"):
        return tzinfo.localize(naive)
    return naive.replace(tzinfo=tzinfo)


def scheduler_state_path(
    job_name: str, config: Mapping[str, Any] | None = None
) -> Path:
    """Return the persisted state path for a daily batch job."""
    active_config = config or DEFAULT_CONFIG
    cache_dir = Path(active_config["data_cache_dir"]).expanduser().resolve()
    return cache_dir / "batch_runner" / f"{job_name}.json"


def load_scheduler_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_scheduler_state(path: Path, state: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def next_scheduled_run(now: datetime, run_time: dtime, tzinfo) -> datetime:
    """Return the next occurrence of run_time after now."""
    scheduled_today = localize_datetime(now.date(), run_time, tzinfo)
    if now < scheduled_today:
        return scheduled_today
    return localize_datetime(now.date() + timedelta(days=1), run_time, tzinfo)


def build_batch_config(
    *,
    reasoning_effort: str,
    output_language: str,
    research_depth: int,
    checkpoint_enabled: bool,
    base_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the TradingAgents config used by automated batch runs."""
    config = dict(base_config or DEFAULT_CONFIG)
    config["openai_reasoning_effort"] = reasoning_effort
    config["output_language"] = output_language
    config["max_debate_rounds"] = research_depth
    config["max_risk_discuss_rounds"] = research_depth
    config["checkpoint_enabled"] = checkpoint_enabled
    return config


def results_manifest(results: Sequence[BatchRunResult]) -> list[dict[str, Any]]:
    return [asdict(result) for result in results]


def run_batch_once(
    *,
    tickers: Sequence[str],
    analysis_date: str,
    config: Mapping[str, Any],
    output_dir: Path | None = None,
) -> tuple[list[BatchRunResult], Path, Path]:
    """Run TradingAgents sequentially for each ticker and write a combined report."""
    batch_output_dir = (output_dir or daily_reports_dir(analysis_date, config)).expanduser()
    batch_output_dir.mkdir(parents=True, exist_ok=True)

    results: list[BatchRunResult] = []
    combined_entries: list[CombinedReportEntry] = []

    for ticker in parse_tickers(tickers):
        started_at = datetime.now().astimezone()
        LOGGER.info("Starting analysis for %s on %s", ticker, analysis_date)
        try:
            from tradingagents.graph.trading_graph import TradingAgentsGraph

            graph = TradingAgentsGraph(
                selected_analysts=ALL_ANALYSTS,
                debug=False,
                config=dict(config),
            )
            final_state, decision = graph.propagate(ticker, analysis_date)
            report_dir = batch_output_dir / ticker
            report_file = save_report_to_disk(final_state, ticker, report_dir)
            finished_at = datetime.now().astimezone()

            result = BatchRunResult(
                ticker=ticker,
                status="completed",
                decision=decision,
                report_dir=str(report_dir),
                report_file=str(report_file),
                started_at=started_at.isoformat(),
                finished_at=finished_at.isoformat(),
            )
            LOGGER.info("Completed %s with decision %s", ticker, decision)
            combined_entries.append(
                CombinedReportEntry(
                    ticker=ticker,
                    status="completed",
                    decision=decision,
                    report_file=report_file,
                )
            )
        except Exception as exc:
            finished_at = datetime.now().astimezone()
            error_text = f"{type(exc).__name__}: {exc}"
            result = BatchRunResult(
                ticker=ticker,
                status="failed",
                error=error_text,
                started_at=started_at.isoformat(),
                finished_at=finished_at.isoformat(),
            )
            LOGGER.exception("Analysis failed for %s", ticker)
            combined_entries.append(
                CombinedReportEntry(
                    ticker=ticker,
                    status="failed",
                    error=error_text,
                )
            )

        results.append(result)

    manifest_path = batch_output_dir / "batch_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "analysis_date": analysis_date,
                "tickers": list(parse_tickers(tickers)),
                "results": results_manifest(results),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    combined_report_path = build_combined_daily_report(
        analysis_date,
        combined_entries,
        batch_output_dir / "combined_report.md",
        language=config.get("output_language", "English"),
        reasoning_effort=config.get("openai_reasoning_effort"),
    )

    return results, combined_report_path, manifest_path


def run_daily_loop(args: argparse.Namespace) -> int:
    """Run the batch job once per day at the configured time."""
    tzinfo = resolve_timezone(args.timezone)
    run_time = parse_run_time(args.run_at)
    config = build_batch_config(
        reasoning_effort=args.reasoning_effort,
        output_language=args.language,
        research_depth=args.research_depth,
        checkpoint_enabled=args.checkpoint,
    )
    state_path = scheduler_state_path(args.job_name, config)

    LOGGER.info(
        "Daily batch scheduler started for %s at %s (%s)",
        ", ".join(args.tickers),
        args.run_at,
        getattr(tzinfo, "zone", tzinfo),
    )

    while True:
        now = datetime.now(tzinfo)
        today = now.date().isoformat()
        state = load_scheduler_state(state_path)
        last_completed_date = state.get("last_completed_date")
        last_attempt_at = state.get("last_attempt_at")
        retry_after = None
        if last_attempt_at:
            retry_after = datetime.fromisoformat(last_attempt_at)

        scheduled_today = localize_datetime(now.date(), run_time, tzinfo)
        can_retry = retry_after is None or now >= retry_after + timedelta(
            minutes=args.retry_minutes
        )

        if now >= scheduled_today and last_completed_date != today and can_retry:
            LOGGER.info("Launching scheduled batch for %s", today)
            save_scheduler_state(
                state_path,
                {
                    **state,
                    "last_attempt_at": now.isoformat(),
                },
            )

            results, combined_report_path, manifest_path = run_batch_once(
                tickers=args.tickers,
                analysis_date=today,
                config=config,
            )

            if all(result.status == "completed" for result in results):
                save_scheduler_state(
                    state_path,
                    {
                        "last_attempt_at": now.isoformat(),
                        "last_completed_date": today,
                        "combined_report": str(combined_report_path),
                        "manifest": str(manifest_path),
                    },
                )
                LOGGER.info("Daily batch for %s completed successfully", today)
            else:
                LOGGER.warning(
                    "Daily batch for %s finished with failures. Will retry in %s minute(s).",
                    today,
                    args.retry_minutes,
                )
            continue

        next_run = next_scheduled_run(now, run_time, tzinfo)
        if now >= scheduled_today and last_completed_date != today and retry_after is not None:
            retry_time = retry_after + timedelta(minutes=args.retry_minutes)
            if retry_time > now and retry_time < next_run:
                next_run = retry_time

        sleep_seconds = max(1, int((next_run - now).total_seconds()))
        LOGGER.info("Next scheduler wake-up at %s", next_run.isoformat())
        time.sleep(sleep_seconds)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run TradingAgents sequentially for a list of tickers, save one report "
            "per ticker, and produce a combined markdown report for the day."
        )
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=parse_tickers(os.getenv("BATCH_TICKERS")),
        help="Ticker symbols to analyze. Accepts space-separated or comma-separated values.",
    )
    parser.add_argument(
        "--analysis-date",
        default=None,
        help="Analysis date in YYYY-MM-DD format. Defaults to today for one-shot mode.",
    )
    parser.add_argument(
        "--language",
        default=os.getenv("BATCH_OUTPUT_LANGUAGE", "English"),
        help="Output language for analyst reports and final decisions.",
    )
    parser.add_argument(
        "--reasoning-effort",
        default=os.getenv("BATCH_REASONING_EFFORT", "high"),
        help="OpenAI reasoning effort to use for the automated batch.",
    )
    parser.add_argument(
        "--research-depth",
        type=int,
        default=int(os.getenv("BATCH_RESEARCH_DEPTH", "1")),
        help="Debate depth for research and risk-management rounds.",
    )
    parser.add_argument(
        "--daily",
        action="store_true",
        help="Keep the process running and execute the batch once per day.",
    )
    parser.add_argument(
        "--run-at",
        default=os.getenv("BATCH_RUN_AT", "09:00"),
        help="Daily scheduler time in HH:MM format.",
    )
    parser.add_argument(
        "--timezone",
        default=os.getenv("BATCH_TIMEZONE"),
        help="IANA timezone for the scheduler, for example America/New_York.",
    )
    parser.add_argument(
        "--retry-minutes",
        type=int,
        default=int(os.getenv("BATCH_RETRY_MINUTES", "30")),
        help="When a daily run fails, wait this many minutes before retrying.",
    )
    parser.add_argument(
        "--job-name",
        default=os.getenv("BATCH_JOB_NAME", "daily-tradingagents"),
        help="State file name for the daily scheduler.",
    )
    parser.add_argument(
        "--checkpoint",
        dest="checkpoint",
        action="store_true",
        default=os.getenv("BATCH_CHECKPOINT", "true").lower() not in {"0", "false", "no"},
        help="Enable checkpoint/resume for automated runs.",
    )
    parser.add_argument(
        "--no-checkpoint",
        dest="checkpoint",
        action="store_false",
        help="Disable checkpoint/resume for automated runs.",
    )
    parser.add_argument(
        "--output-dir",
        default=os.getenv("BATCH_OUTPUT_DIR"),
        help="Optional custom directory for the day's reports.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.tickers = parse_tickers(args.tickers)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.daily:
        return run_daily_loop(args)

    tzinfo = resolve_timezone(args.timezone)
    analysis_date = args.analysis_date or datetime.now(tzinfo).date().isoformat()
    config = build_batch_config(
        reasoning_effort=args.reasoning_effort,
        output_language=args.language,
        research_depth=args.research_depth,
        checkpoint_enabled=args.checkpoint,
    )
    output_dir = Path(args.output_dir).expanduser() if args.output_dir else None

    results, combined_report_path, manifest_path = run_batch_once(
        tickers=args.tickers,
        analysis_date=analysis_date,
        config=config,
        output_dir=output_dir,
    )

    failed = [result for result in results if result.status != "completed"]
    if failed:
        LOGGER.error(
            "Batch finished with %s failed ticker(s). Combined report: %s",
            len(failed),
            combined_report_path,
        )
        LOGGER.error("Manifest written to %s", manifest_path)
        return 1

    LOGGER.info("Combined report written to %s", combined_report_path)
    LOGGER.info("Manifest written to %s", manifest_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
