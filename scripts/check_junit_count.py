"""pytest --junitxml 결과에서 실제로 돈 시험 수가 하한 이상이고, 실패·오류·건너뜀이 없는지 본다.

사용: python3 scripts/check_junit_count.py <junit.xml> <하한>
수집 수(--co)가 아니라 실행 결과를 세므로 -k, --deselect로 일부만 돌리면 실패한다.
"""

import sys
import xml.etree.ElementTree as ET


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: check_junit_count.py <junit.xml> <floor>", file=sys.stderr)
        return 2
    path, floor = argv[0], int(argv[1])
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError) as e:
        print(f"junit 결과를 읽지 못했다: {path}: {e}", file=sys.stderr)
        return 2
    suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
    totals = {k: sum(int(s.get(k, 0)) for s in suites) for k in ("tests", "failures", "errors", "skipped")}
    print(f"junit: {totals} (floor {floor})")
    if totals["tests"] < floor:
        print(f"실행한 시험 수 {totals['tests']}가 하한 {floor}보다 적다", file=sys.stderr)
        return 1
    if totals["failures"] or totals["errors"] or totals["skipped"]:
        print("실패·오류·건너뜀이 있다", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
