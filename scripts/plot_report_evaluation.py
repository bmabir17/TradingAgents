from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
from html import escape
from pathlib import Path


RATING_ORDER = ["Sell", "Underweight", "Hold", "Overweight", "Buy"]
TICKER_COLORS = {
    "AAPL": "#2563eb",
    "TSLA": "#dc2626",
    "SPY": "#059669",
    "NVDA": "#7c3aed",
}
RATING_COLORS = {
    "Sell": "#b91c1c",
    "Underweight": "#f97316",
    "Hold": "#64748b",
    "Overweight": "#0ea5e9",
    "Buy": "#16a34a",
}


@dataclass(frozen=True)
class EvalRow:
    report_date: str
    ticker: str
    rating: str
    base_portfolio_usd: float | None
    position_notional_usd: float | None
    stock_pl_usd: float | None
    strategy_pl_usd: float | None
    edge_vs_hold_usd: float | None
    stock_return_pct: float | None
    strategy_return_pct: float | None
    edge_vs_hold_pct: float | None
    alpha_pct: float | None
    outcome_status: str


@dataclass(frozen=True)
class VisualArtifacts:
    ticker_chart_path: Path
    edge_chart_path: Path
    rating_chart_path: Path
    dashboard_path: Path
    visuals_md_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create SVG/HTML charts from a report evaluation CSV."
    )
    parser.add_argument("csv_path", help="Path to the evaluation CSV.")
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Directory for generated charts. Defaults to the CSV directory.",
    )
    return parser.parse_args()


def parse_float(value: str) -> float | None:
    value = (value or "").strip()
    if not value:
        return None
    return float(value)


def load_rows(csv_path: Path) -> list[EvalRow]:
    rows: list[EvalRow] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            rows.append(
                EvalRow(
                    report_date=raw["report_date"],
                    ticker=raw["ticker"],
                    rating=raw["rating"],
                    base_portfolio_usd=parse_float(raw.get("base_portfolio_usd", "")),
                    position_notional_usd=parse_float(raw.get("position_notional_usd", "")),
                    stock_pl_usd=parse_float(raw.get("stock_pl_usd", "")),
                    strategy_pl_usd=parse_float(raw.get("strategy_pl_usd", "")),
                    edge_vs_hold_usd=parse_float(raw.get("edge_vs_hold_usd", "")),
                    stock_return_pct=parse_float(raw["stock_return_pct"]),
                    strategy_return_pct=parse_float(raw["strategy_return_pct"]),
                    edge_vs_hold_pct=parse_float(raw["edge_vs_hold_pct"]),
                    alpha_pct=parse_float(raw["alpha_pct"]),
                    outcome_status=raw["outcome_status"],
                )
            )
    return rows


def is_evaluated(row: EvalRow) -> bool:
    return row.outcome_status in {"full_horizon", "partial_horizon"}


def pct(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value * 100:.2f}%"


def usd(value: float | None) -> str:
    if value is None:
        return "-"
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.2f}"


def avg(values: list[float]) -> float:
    return sum(values) / len(values)


def domain(values: list[float], *, include_zero: bool = True) -> tuple[float, float]:
    if not values:
        return -1.0, 1.0
    lo = min(values)
    hi = max(values)
    if include_zero:
        lo = min(lo, 0.0)
        hi = max(hi, 0.0)
    if lo == hi:
        pad = max(abs(lo) * 0.2, 0.01)
        return lo - pad, hi + pad
    pad = (hi - lo) * 0.15
    return lo - pad, hi + pad


def y_scale(value: float, y_min: float, y_max: float, top: float, height: float) -> float:
    usable = y_max - y_min
    if usable == 0:
        return top + height / 2
    return top + (y_max - value) * height / usable


def build_grouped_bar_chart(
    categories: list[str],
    series: list[tuple[str, str, list[float]]],
    title: str,
    subtitle: str,
    value_formatter,
) -> str:
    width = 1080
    height = 560
    left = 88
    right = 40
    top = 92
    bottom = 88
    plot_w = width - left - right
    plot_h = height - top - bottom

    all_values = [value for _, _, values in series for value in values]
    y_min, y_max = domain(all_values, include_zero=True)
    zero_y = y_scale(0.0, y_min, y_max, top, plot_h)

    ticks = [y_min + (y_max - y_min) * step / 4 for step in range(5)]
    cat_w = plot_w / max(len(categories), 1)
    group_w = min(cat_w * 0.68, 160)
    bar_w = group_w / max(len(series), 1)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f8fafc"/>',
        f'<text x="{left}" y="42" font-size="28" font-family="Segoe UI, Arial, sans-serif" font-weight="700" fill="#0f172a">{escape(title)}</text>',
        f'<text x="{left}" y="68" font-size="14" font-family="Segoe UI, Arial, sans-serif" fill="#475569">{escape(subtitle)}</text>',
    ]

    for tick in ticks:
        y = y_scale(tick, y_min, y_max, top, plot_h)
        parts.append(f'<line x1="{left}" y1="{y:.2f}" x2="{width-right}" y2="{y:.2f}" stroke="#dbe4ee" stroke-width="1"/>')
        parts.append(
            f'<text x="{left-12}" y="{y+5:.2f}" text-anchor="end" font-size="12" font-family="Segoe UI, Arial, sans-serif" fill="#64748b">{value_formatter(tick)}</text>'
        )

    parts.append(f'<line x1="{left}" y1="{zero_y:.2f}" x2="{width-right}" y2="{zero_y:.2f}" stroke="#94a3b8" stroke-width="1.5"/>')

    for idx, category in enumerate(categories):
        cx = left + cat_w * idx + cat_w / 2
        start_x = cx - group_w / 2
        for s_idx, (_, color, values) in enumerate(series):
            value = values[idx]
            x = start_x + s_idx * bar_w + 6
            y = y_scale(max(value, 0.0), y_min, y_max, top, plot_h)
            y_zero = y_scale(min(value, 0.0), y_min, y_max, top, plot_h)
            bar_h = max(abs(y_zero - y), 1.5)
            parts.append(
                f'<rect x="{x:.2f}" y="{min(y, y_zero):.2f}" width="{bar_w-12:.2f}" height="{bar_h:.2f}" rx="8" fill="{color}"/>'
            )

        parts.append(
            f'<text x="{cx:.2f}" y="{height-34}" text-anchor="middle" font-size="13" font-family="Segoe UI, Arial, sans-serif" fill="#0f172a">{escape(category)}</text>'
        )

    legend_x = width - right - 240
    legend_y = 36
    for idx, (label, color, _) in enumerate(series):
        x = legend_x + idx * 120
        parts.append(f'<rect x="{x}" y="{legend_y}" width="16" height="16" rx="4" fill="{color}"/>')
        parts.append(
            f'<text x="{x+24}" y="{legend_y+13}" font-size="13" font-family="Segoe UI, Arial, sans-serif" fill="#334155">{escape(label)}</text>'
        )

    parts.append("</svg>")
    return "".join(parts)


def build_line_chart(
    x_labels: list[str],
    series: list[tuple[str, str, list[float | None]]],
    title: str,
    subtitle: str,
    value_formatter,
) -> str:
    width = 1240
    height = 620
    left = 90
    right = 48
    top = 92
    bottom = 110
    plot_w = width - left - right
    plot_h = height - top - bottom

    all_values = [value for _, _, values in series for value in values if value is not None]
    y_min, y_max = domain(all_values, include_zero=True)
    zero_y = y_scale(0.0, y_min, y_max, top, plot_h)
    ticks = [y_min + (y_max - y_min) * step / 5 for step in range(6)]
    step_x = plot_w / max(len(x_labels) - 1, 1)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f8fafc"/>',
        f'<text x="{left}" y="42" font-size="28" font-family="Segoe UI, Arial, sans-serif" font-weight="700" fill="#0f172a">{escape(title)}</text>',
        f'<text x="{left}" y="68" font-size="14" font-family="Segoe UI, Arial, sans-serif" fill="#475569">{escape(subtitle)}</text>',
    ]

    for tick in ticks:
        y = y_scale(tick, y_min, y_max, top, plot_h)
        parts.append(f'<line x1="{left}" y1="{y:.2f}" x2="{width-right}" y2="{y:.2f}" stroke="#dbe4ee" stroke-width="1"/>')
        parts.append(
            f'<text x="{left-12}" y="{y+5:.2f}" text-anchor="end" font-size="12" font-family="Segoe UI, Arial, sans-serif" fill="#64748b">{value_formatter(tick)}</text>'
        )

    parts.append(f'<line x1="{left}" y1="{zero_y:.2f}" x2="{width-right}" y2="{zero_y:.2f}" stroke="#94a3b8" stroke-width="1.5"/>')

    for idx, label in enumerate(x_labels):
        x = left + idx * step_x
        if len(x_labels) <= 10 or idx % 2 == 0 or idx == len(x_labels) - 1:
            parts.append(
                f'<text x="{x:.2f}" y="{height-52}" text-anchor="end" transform="rotate(-35 {x:.2f},{height-52})" font-size="12" font-family="Segoe UI, Arial, sans-serif" fill="#475569">{escape(label)}</text>'
            )

    legend_x = left
    legend_y = height - 24
    for idx, (label, color, values) in enumerate(series):
        points = []
        for x_idx, value in enumerate(values):
            if value is None:
                continue
            x = left + x_idx * step_x
            y = y_scale(value, y_min, y_max, top, plot_h)
            points.append((x, y))

        if points:
            polyline = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
            parts.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round" points="{polyline}"/>'
            )
            for x, y in points:
                parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4.5" fill="{color}" stroke="#ffffff" stroke-width="2"/>')

        legend_item_x = legend_x + idx * 150
        parts.append(f'<rect x="{legend_item_x}" y="{legend_y-13}" width="18" height="18" rx="4" fill="{color}"/>')
        parts.append(
            f'<text x="{legend_item_x+26}" y="{legend_y+1}" font-size="13" font-family="Segoe UI, Arial, sans-serif" fill="#334155">{escape(label)}</text>'
        )

    parts.append("</svg>")
    return "".join(parts)


def build_single_bar_chart(
    categories: list[str],
    values: list[float],
    colors: list[str],
    counts: list[int],
    title: str,
    subtitle: str,
    value_formatter,
) -> str:
    width = 1080
    height = 560
    left = 88
    right = 40
    top = 92
    bottom = 88
    plot_w = width - left - right
    plot_h = height - top - bottom
    y_min, y_max = domain(values, include_zero=True)
    zero_y = y_scale(0.0, y_min, y_max, top, plot_h)
    ticks = [y_min + (y_max - y_min) * step / 4 for step in range(5)]
    bar_slot = plot_w / max(len(categories), 1)
    bar_w = min(bar_slot * 0.52, 120)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f8fafc"/>',
        f'<text x="{left}" y="42" font-size="28" font-family="Segoe UI, Arial, sans-serif" font-weight="700" fill="#0f172a">{escape(title)}</text>',
        f'<text x="{left}" y="68" font-size="14" font-family="Segoe UI, Arial, sans-serif" fill="#475569">{escape(subtitle)}</text>',
    ]

    for tick in ticks:
        y = y_scale(tick, y_min, y_max, top, plot_h)
        parts.append(f'<line x1="{left}" y1="{y:.2f}" x2="{width-right}" y2="{y:.2f}" stroke="#dbe4ee" stroke-width="1"/>')
        parts.append(
            f'<text x="{left-12}" y="{y+5:.2f}" text-anchor="end" font-size="12" font-family="Segoe UI, Arial, sans-serif" fill="#64748b">{value_formatter(tick)}</text>'
        )

    parts.append(f'<line x1="{left}" y1="{zero_y:.2f}" x2="{width-right}" y2="{zero_y:.2f}" stroke="#94a3b8" stroke-width="1.5"/>')

    for idx, category in enumerate(categories):
        cx = left + bar_slot * idx + bar_slot / 2
        value = values[idx]
        color = colors[idx]
        y = y_scale(max(value, 0.0), y_min, y_max, top, plot_h)
        y_zero = y_scale(min(value, 0.0), y_min, y_max, top, plot_h)
        bar_h = max(abs(y_zero - y), 1.5)
        parts.append(
            f'<rect x="{cx - bar_w/2:.2f}" y="{min(y, y_zero):.2f}" width="{bar_w:.2f}" height="{bar_h:.2f}" rx="10" fill="{color}"/>'
        )
        label_y = min(y, y_zero) - 10 if value >= 0 else max(y, y_zero) + 22
        parts.append(
            f'<text x="{cx:.2f}" y="{label_y:.2f}" text-anchor="middle" font-size="12" font-family="Segoe UI, Arial, sans-serif" fill="#334155">{value_formatter(value)} | n={counts[idx]}</text>'
        )
        parts.append(
            f'<text x="{cx:.2f}" y="{height-34}" text-anchor="middle" font-size="13" font-family="Segoe UI, Arial, sans-serif" fill="#0f172a">{escape(category)}</text>'
        )

    parts.append("</svg>")
    return "".join(parts)


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def generate_visuals(csv_path: Path, out_dir: Path | None = None, *, verbose: bool = True) -> VisualArtifacts:
    csv_path = Path(csv_path)
    out_dir = Path(out_dir) if out_dir else csv_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(csv_path)
    evaluated_rows = [row for row in rows if is_evaluated(row)]
    if not evaluated_rows:
        raise SystemExit(f"No evaluated rows found in {csv_path}")

    stem = csv_path.stem
    base_portfolio_usd = next(
        (row.base_portfolio_usd for row in evaluated_rows if row.base_portfolio_usd is not None),
        1000.0,
    )

    by_ticker: dict[str, list[EvalRow]] = defaultdict(list)
    by_rating: dict[str, list[EvalRow]] = defaultdict(list)
    by_date_ticker: dict[tuple[str, str], EvalRow] = {}
    dates: list[str] = []
    seen_dates: set[str] = set()

    for row in evaluated_rows:
        by_ticker[row.ticker].append(row)
        by_rating[row.rating].append(row)
        by_date_ticker[(row.report_date, row.ticker)] = row
        if row.report_date not in seen_dates:
            seen_dates.add(row.report_date)
            dates.append(row.report_date)

    tickers = sorted(by_ticker)
    ticker_stock = [avg([row.stock_pl_usd for row in by_ticker[ticker] if row.stock_pl_usd is not None]) for ticker in tickers]
    ticker_strategy = [avg([row.strategy_pl_usd for row in by_ticker[ticker] if row.strategy_pl_usd is not None]) for ticker in tickers]

    ticker_chart = build_grouped_bar_chart(
        tickers,
        [
            ("Avg hold P/L", "#94a3b8", ticker_stock),
            ("Avg strategy P/L", "#0f766e", ticker_strategy),
        ],
        title="Average Dollar P/L by Ticker",
        subtitle=f"Each row is scored as an independent ${base_portfolio_usd:,.0f} reference trade.",
        value_formatter=usd,
    )
    ticker_chart_path = out_dir / f"{stem}_avg_by_ticker.svg"
    write_text(ticker_chart_path, ticker_chart)

    line_series: list[tuple[str, str, list[float | None]]] = []
    for ticker in tickers:
        values: list[float | None] = []
        for report_date in dates:
            row = by_date_ticker.get((report_date, ticker))
            values.append(row.edge_vs_hold_usd if row else None)
        line_series.append((ticker, TICKER_COLORS.get(ticker, "#334155"), values))

    edge_chart = build_line_chart(
        dates,
        line_series,
        title="Dollar Edge vs Hold by Report Date",
        subtitle="Positive values mean the report's rating earned more dollars than a plain 1.0x hold.",
        value_formatter=usd,
    )
    edge_chart_path = out_dir / f"{stem}_edge_by_date.svg"
    write_text(edge_chart_path, edge_chart)

    rating_categories = [rating for rating in RATING_ORDER if rating in by_rating]
    rating_values = [
        avg([row.edge_vs_hold_usd for row in by_rating[rating] if row.edge_vs_hold_usd is not None])
        for rating in rating_categories
    ]
    rating_counts = [len(by_rating[rating]) for rating in rating_categories]
    rating_colors = [RATING_COLORS[rating] for rating in rating_categories]

    rating_chart = build_single_bar_chart(
        rating_categories,
        rating_values,
        rating_colors,
        rating_counts,
        title="Average Dollar Edge vs Hold by Rating",
        subtitle="Shows whether each rating tier added or cost dollars relative to a simple hold.",
        value_formatter=usd,
    )
    rating_chart_path = out_dir / f"{stem}_edge_by_rating.svg"
    write_text(rating_chart_path, rating_chart)

    avg_stock = avg([row.stock_pl_usd for row in evaluated_rows if row.stock_pl_usd is not None])
    avg_strategy = avg([row.strategy_pl_usd for row in evaluated_rows if row.strategy_pl_usd is not None])
    avg_edge = avg([row.edge_vs_hold_usd for row in evaluated_rows if row.edge_vs_hold_usd is not None])
    total_strategy = sum(row.strategy_pl_usd for row in evaluated_rows if row.strategy_pl_usd is not None)
    total_edge = sum(row.edge_vs_hold_usd for row in evaluated_rows if row.edge_vs_hold_usd is not None)
    partial_count = sum(1 for row in evaluated_rows if row.outcome_status == "partial_horizon")
    failed_count = sum(1 for row in rows if row.outcome_status == "report_failed")
    pending_count = sum(1 for row in rows if row.outcome_status == "pending_price_data")

    table_rows = []
    for ticker in tickers:
        ticker_rows = by_ticker[ticker]
        table_rows.append(
            "<tr>"
            f"<td>{escape(ticker)}</td>"
            f"<td>{len(ticker_rows)}</td>"
            f"<td>{usd(sum(row.strategy_pl_usd for row in ticker_rows if row.strategy_pl_usd is not None))}</td>"
            f"<td>{usd(avg([row.strategy_pl_usd for row in ticker_rows if row.strategy_pl_usd is not None]))}</td>"
            f"<td>{usd(avg([row.edge_vs_hold_usd for row in ticker_rows if row.edge_vs_hold_usd is not None]))}</td>"
            "</tr>"
        )

    dashboard_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Daily Report Evaluation Dashboard</title>
  <style>
    :root {{
      --bg: #f8fafc;
      --card: #ffffff;
      --line: #dbe4ee;
      --text: #0f172a;
      --muted: #475569;
      --shadow: 0 18px 40px rgba(15, 23, 42, 0.08);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: "Segoe UI", Arial, sans-serif;
      background: radial-gradient(circle at top left, #dbeafe 0%, #f8fafc 35%, #f8fafc 100%);
      color: var(--text);
    }}
    main {{
      max-width: 1320px;
      margin: 0 auto;
      padding: 36px 24px 56px;
    }}
    h1 {{
      margin: 0 0 10px;
      font-size: 40px;
      line-height: 1.05;
    }}
    p.lead {{
      margin: 0 0 28px;
      color: var(--muted);
      max-width: 860px;
      line-height: 1.6;
    }}
    .cards {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 16px;
      margin-bottom: 22px;
    }}
    .card {{
      background: var(--card);
      border: 1px solid rgba(148, 163, 184, 0.18);
      border-radius: 20px;
      padding: 18px 20px;
      box-shadow: var(--shadow);
    }}
    .label {{
      font-size: 12px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: #64748b;
      margin-bottom: 8px;
    }}
    .value {{
      font-size: 30px;
      font-weight: 700;
    }}
    .sub {{
      margin-top: 6px;
      color: var(--muted);
      font-size: 14px;
    }}
    .panel {{
      background: var(--card);
      border: 1px solid rgba(148, 163, 184, 0.18);
      border-radius: 24px;
      padding: 18px;
      box-shadow: var(--shadow);
      margin-top: 18px;
    }}
    .panel img {{
      display: block;
      width: 100%;
      height: auto;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      margin-top: 10px;
      font-size: 14px;
    }}
    th, td {{
      text-align: left;
      padding: 12px 10px;
      border-bottom: 1px solid var(--line);
    }}
    th {{
      color: #475569;
      font-weight: 600;
    }}
    code {{
      background: #e2e8f0;
      border-radius: 8px;
      padding: 2px 6px;
      font-size: 0.95em;
    }}
  </style>
</head>
<body>
  <main>
    <h1>Daily Report Evaluation Dashboard</h1>
    <p class="lead">
      Visual summary for <code>{escape(csv_path.name)}</code>. Each scored row is converted into dollar P/L using a base portfolio size of
      <code>{usd(base_portfolio_usd)}</code>. These charts use the normalized long-only exposure ladder from the evaluator:
      <code>Sell=0.0x</code>, <code>Underweight=0.5x</code>, <code>Hold=1.0x</code>, <code>Overweight=1.5x</code>, <code>Buy=2.0x</code>.
    </p>

    <section class="cards">
      <div class="card">
        <div class="label">Evaluated Rows</div>
        <div class="value">{len(evaluated_rows)}</div>
        <div class="sub">{partial_count} partial-horizon rows included</div>
      </div>
      <div class="card">
        <div class="label">Avg Hold P/L</div>
        <div class="value">{usd(avg_stock)}</div>
        <div class="sub">Per-row dollar P/L from a plain 1.0x hold</div>
      </div>
      <div class="card">
        <div class="label">Avg Strategy P/L</div>
        <div class="value">{usd(avg_strategy)}</div>
        <div class="sub">Per-row dollar P/L implied by the report rating</div>
      </div>
      <div class="card">
        <div class="label">Total Strategy P/L</div>
        <div class="value">{usd(total_strategy)}</div>
        <div class="sub">Sum of independent row-level strategy outcomes</div>
      </div>
      <div class="card">
        <div class="label">Total Edge vs Hold</div>
        <div class="value">{usd(total_edge)}</div>
        <div class="sub">Positive means the ratings beat plain hold in dollars</div>
      </div>
      <div class="card">
        <div class="label">Non-Scored Rows</div>
        <div class="value">{failed_count + pending_count}</div>
        <div class="sub">{failed_count} failed, {pending_count} pending price data</div>
      </div>
    </section>

    <section class="panel">
      <img src="{escape(ticker_chart_path.name)}" alt="Average return by ticker">
    </section>

    <section class="panel">
      <img src="{escape(edge_chart_path.name)}" alt="Edge versus hold by report date">
    </section>

    <section class="panel">
      <img src="{escape(rating_chart_path.name)}" alt="Average edge versus hold by rating">
    </section>

    <section class="panel">
      <h2 style="margin: 4px 0 0; font-size: 24px;">Ticker Summary</h2>
      <table>
        <thead>
          <tr>
            <th>Ticker</th>
            <th>Rows</th>
            <th>Total Strategy P/L</th>
            <th>Avg Strategy P/L</th>
            <th>Avg Edge vs Hold</th>
          </tr>
        </thead>
        <tbody>
          {''.join(table_rows)}
        </tbody>
      </table>
    </section>
  </main>
</body>
</html>
"""
    dashboard_path = out_dir / f"{stem}_dashboard.html"
    write_text(dashboard_path, dashboard_html)

    visuals_md = f"""# Evaluation Visuals

Open the dashboard: [{dashboard_path.name}](./{dashboard_path.name})

## Average Dollar P/L by Ticker

![Average return by ticker](./{ticker_chart_path.name})

## Dollar Edge vs Hold by Report Date

![Edge vs hold by report date](./{edge_chart_path.name})

## Average Dollar Edge vs Hold by Rating

![Average edge vs hold by rating](./{rating_chart_path.name})
"""
    visuals_md_path = out_dir / f"{stem}_visuals.md"
    write_text(visuals_md_path, visuals_md)

    if verbose:
        print(f"Wrote {ticker_chart_path}")
        print(f"Wrote {edge_chart_path}")
        print(f"Wrote {rating_chart_path}")
        print(f"Wrote {dashboard_path}")
        print(f"Wrote {visuals_md_path}")

    return VisualArtifacts(
        ticker_chart_path=ticker_chart_path,
        edge_chart_path=edge_chart_path,
        rating_chart_path=rating_chart_path,
        dashboard_path=dashboard_path,
        visuals_md_path=visuals_md_path,
    )


def main() -> int:
    args = parse_args()
    generate_visuals(
        csv_path=Path(args.csv_path),
        out_dir=Path(args.out_dir) if args.out_dir else None,
        verbose=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
