"""Run the ch11 whole-engine distribution tests and write their table record."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PYTEST_ARGS = [
    "tests/test_ch11_engine_distribution.py",
    "-k", "test_whole_engine_joint_distribution_matches_target",
    "-s",
]
TABLE_COLUMNS = ["gamma", "chi2", "p_value", "df", "n", "min_expected"]


def _json_objects(text: str) -> list[dict]:
    objects = []
    for line in text.splitlines():
        start = line.find("{")
        if start < 0:
            continue
        try:
            obj = json.loads(line[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            objects.append(obj)
    return objects


def _distribution_rows(text: str) -> list[dict]:
    rows = [
        obj for obj in _json_objects(text)
        if "gamma" in obj and all(name in obj for name in TABLE_COLUMNS)
    ]
    return sorted(rows, key=lambda row: row["gamma"])


def _chi2_from_pytest_output(text: str) -> float | None:
    """Return the first chi2 value for compatibility with stdout callers."""
    for obj in _json_objects(text):
        if "chi2" in obj:
            return obj["chi2"]
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="run_ch11_distribution.py")
    parser.add_argument("--table-out", default=None)
    args = parser.parse_args(argv)
    result = subprocess.run(
        [sys.executable, "-m", "pytest", *PYTEST_ARGS],
        cwd=ROOT, capture_output=True, text=True,
    )
    sys.stdout.write(result.stdout)
    if result.stdout and not result.stdout.endswith("\n"):
        sys.stdout.write("\n")
    if result.returncode != 0:
        sys.stderr.write(result.stderr)
        return result.returncode
    rows = _distribution_rows(result.stdout)
    if not rows:
        sys.stderr.write("distribution rows were not found in pytest output\n")
        return 1
    if args.table_out:
        from mie.report import write_table

        write_table(
            args.table_out,
            [{"name": name} for name in TABLE_COLUMNS],
            [[row[name] for name in TABLE_COLUMNS] for row in rows],
            {"gammas": [row["gamma"] for row in rows]},
        )
    print(json.dumps({"value": rows[0]["chi2"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
