"""Command line interface.

allocation download        fetch prices, rates and sector weights into data/cache
allocation run             work out today's allocations and write output/report.html
allocation run --sample    the same on the saved sample, with no network
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from . import __version__

EXIT_OK, EXIT_ERROR = 0, 1


def cmd_download(args) -> int:
    from .sources import download

    on_file = pd.read_csv(args.data / "ishares" / "sector_weights.csv", index_col="date", parse_dates=True)
    download(args.cache, on_file)
    return EXIT_OK


def cmd_run(args) -> int:
    from . import analysis, load, pipeline, report
    from .policy import CLASSES
    from .text import day, label, number, pct

    data, side = load.dataset(args.data, None if args.sample else args.cache)
    results = pipeline.run(data)
    answers = analysis.answer(results, side, args.data)
    path = report.write(results, side, answers, args.out)
    t = results.table
    print(
        f"Prices to {day(side['prices'])}. Record from {results.monthly.index[0]} to {results.monthly.index[-1]}, after"
        " costs."
    )
    if len(side["late"]):
        print(
            f"No dividend yet this month for {', '.join(side['late']['fund'])}, usually paid by now. If it is only"
            " late, the latest returns are a little low."
        )
    print()
    print(
        f"{'Weights today, %':<30}"
        + "".join(f"{c[:11]:>12}" for c in CLASSES)
        + f"{'Return':>9}{'Risk':>8}{'Fall':>8}{'Sharpe':>8}"
    )
    for key, a in results.approaches.items():
        x = t.loc[key]
        print(
            f"{label(a):<30}"
            + "".join(f"{w * 100:>12.1f}" for w in a.today)
            + f"{pct(x['annual_return']):>9}{pct(x['volatility']):>8}{pct(x['max_drawdown']):>8}{number(x['sharpe']):>8}"
        )
    b = t.loc["benchmark"]
    print(
        f"{'Policy benchmark':<30}"
        + " " * 12 * len(CLASSES)
        + f"{pct(b['annual_return']):>9}{pct(b['volatility']):>8}{pct(b['max_drawdown']):>8}{number(b['sharpe']):>8}"
    )
    print(f"\nReport: {path}")
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="allocation", description="Strategic, tactical and dynamic asset allocation on live prices."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("download", help="fetch prices, rates and sector weights into the cache")
    r = sub.add_parser("run", help="work out the allocations and write the report")
    r.add_argument(
        "--sample", action="store_true", help="use the saved sample in data/sample instead of the downloads (offline)"
    )
    r.add_argument("--out", type=Path, default=Path("output"))
    for p in (d, r):
        p.add_argument("--cache", type=Path, default=Path("data/cache"))
        p.add_argument("--data", type=Path, default=Path("data"))
    d.set_defaults(func=cmd_download)
    r.set_defaults(func=cmd_run)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, RuntimeError, FileNotFoundError) as err:
        print(f"error: {err}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
