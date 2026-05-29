import argparse
from pathlib import Path

import pandas as pd


DEFAULT_ARCHIVE_ROOT = "experiment_records"
SOURCE_FILES = {
    "summary": "summary_index.csv",
    "episode": "episode_index.csv",
}


def keep_full_only(df):
    if "reward_mode" in df.columns:
        reward_mode = df["reward_mode"].astype(str).str.strip().str.lower()
        full_mask = reward_mode == "full"
        if full_mask.any():
            return df.loc[full_mask].copy()
    return df


def drop_nte_rows(df):
    text_columns = [
        "method_name",
        "variant_name",
        "model_name",
        "notes",
        "target_var_name",
    ]
    existing = [col for col in text_columns if col in df.columns]
    if not existing:
        return df

    nte_mask = pd.Series(False, index=df.index)
    for col in existing:
        nte_mask = nte_mask | df[col].astype(str).str.contains("NTE", case=False, na=False)

    return df.loc[~nte_mask].copy()


def load_source(archive_root, source):
    archive_root = Path(archive_root)
    if not archive_root.is_absolute():
        archive_root = (Path.cwd() / archive_root).resolve()

    csv_path = archive_root / SOURCE_FILES[source]
    if not csv_path.exists():
        raise FileNotFoundError(f"Archive index not found: {csv_path}")

    return pd.read_csv(csv_path), csv_path


def apply_filters(df, filters):
    for raw_filter in filters:
        if "=" not in raw_filter:
            raise ValueError(f"Invalid filter {raw_filter!r}. Use key=value.")

        key, raw_value = raw_filter.split("=", 1)
        key = key.strip()
        values = [part.strip() for part in raw_value.split(",") if part.strip()]

        if key not in df.columns:
            raise KeyError(f"Column not found: {key}")

        normalized = df[key].astype(str)
        mask = normalized.isin(values)
        df = df.loc[mask]

    return df


def flatten_columns(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [
            "__".join(str(part) for part in col if str(part) != "").strip("_")
            for col in df.columns.to_flat_index()
        ]
    return df


def build_result_table(df, args):
    result = df.copy()

    if args.columns:
        missing = [col for col in args.columns if col not in result.columns]
        if missing:
            raise KeyError(f"Columns not found: {missing}")
        result = result[args.columns]

    if args.pivot_values:
        if not args.pivot_index:
            raise ValueError("--pivot_index is required when using --pivot_values.")
        if not args.pivot_columns:
            raise ValueError("--pivot_columns is required when using --pivot_values.")

        result = pd.pivot_table(
            result,
            index=args.pivot_index,
            columns=args.pivot_columns,
            values=args.pivot_values,
            aggfunc=args.agg,
        )
        if args.reset_index:
            result = result.reset_index()
        result = flatten_columns(result)

    if args.sort_by:
        missing = [col for col in args.sort_by if col not in result.columns]
        if missing:
            raise KeyError(f"Sort columns not found: {missing}")
        result = result.sort_values(args.sort_by, ascending=not args.desc)

    if args.round_digits is not None:
        numeric_cols = result.select_dtypes(include="number").columns
        result.loc[:, numeric_cols] = result.loc[:, numeric_cols].round(args.round_digits)

    if args.head is not None:
        result = result.head(args.head)

    return result


def parse_args():
    parser = argparse.ArgumentParser(description="Filter archived experiment results and export table-ready CSV files.")
    parser.add_argument(
        "--archive_root",
        type=str,
        default=DEFAULT_ARCHIVE_ROOT,
        help="Archive directory created by text.py.",
    )
    parser.add_argument(
        "--source",
        choices=sorted(SOURCE_FILES.keys()),
        default="summary",
        help="Which archived index to use.",
    )
    parser.add_argument(
        "--filter",
        action="append",
        default=[],
        help="Filter rows with key=value or key=v1,v2. Can be repeated.",
    )
    parser.add_argument(
        "--columns",
        nargs="+",
        default=None,
        help="Keep only these columns before optional pivoting.",
    )
    parser.add_argument(
        "--pivot_index",
        nargs="+",
        default=None,
        help="Index columns for pivot_table.",
    )
    parser.add_argument(
        "--pivot_columns",
        type=str,
        default=None,
        help="Column used as pivot columns.",
    )
    parser.add_argument(
        "--pivot_values",
        type=str,
        default=None,
        help="Value column used in pivot_table.",
    )
    parser.add_argument(
        "--agg",
        type=str,
        default="mean",
        help="Aggregation used by pivot_table.",
    )
    parser.add_argument(
        "--sort_by",
        nargs="+",
        default=None,
        help="Sort result by these columns.",
    )
    parser.add_argument(
        "--desc",
        action="store_true",
        help="Sort in descending order.",
    )
    parser.add_argument(
        "--round_digits",
        type=int,
        default=4,
        help="Round numeric columns to this many digits.",
    )
    parser.add_argument(
        "--head",
        type=int,
        default=None,
        help="Only keep the first N rows after filtering.",
    )
    parser.add_argument(
        "--show_columns",
        action="store_true",
        help="Print available columns and exit.",
    )
    parser.add_argument(
        "--reset_index",
        action="store_true",
        help="Reset index after pivoting.",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default=None,
        help="Optional output CSV path.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    df, csv_path = load_source(args.archive_root, args.source)
    df = keep_full_only(df)
    df = drop_nte_rows(df)

    if args.show_columns:
        print(f"Loaded: {csv_path}")
        for column in df.columns:
            print(column)
        return

    result = apply_filters(df, args.filter)
    result = build_result_table(result, args)

    if args.output_csv:
        output_path = Path(args.output_csv)
        if not output_path.is_absolute():
            output_path = (Path.cwd() / output_path).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output_path, index=False)
        print(f"Saved CSV to: {output_path}")

    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
