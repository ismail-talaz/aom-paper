from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Print a compact result table from an evaluation CSV.")
    parser.add_argument("csv", help="Result CSV produced by aom_repro.evaluate.")
    args = parser.parse_args()

    frame = pd.read_csv(Path(args.csv))
    table = frame.pivot_table(
        index=["dataset", "attack"],
        columns="method",
        values="accuracy",
        aggfunc="last",
    )
    print((table * 100.0).round(2).to_string())


if __name__ == "__main__":
    main()

