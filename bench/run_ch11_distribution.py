"""ch11-distribution-test-cpu 레코드 진입점(티켓 F172).

tests/test_ch11_distribution.py의 카이제곱 시험을 -s로 돌리고, 시험이 낸
chi2 키 JSON 줄을 찾아 stdout 마지막 줄에 증거 계약 JSON
{"value": chi2}(unit chi2)를 낸다.

pytest 옵션만으로는 계약 마지막 줄이 될 수 없다: pytest 요약 줄이 항상
마지막에 오고 시험 JSON 줄에는 value 키가 없다(evidence.py 285-299는 stdout
마지막 비어 있지 않은 줄만 읽는다). 그래서 이 래퍼가 pytest 출력을 포획해
그대로 전달한 뒤 value 줄을 마지막에 낸다. pytest가 실패하면 value 줄을
내지 않고 종료 코드를 그대로 전달한다.

시험 코드(tests/test_ch11_distribution.py)는 증거 진입점이라 동결이다:
-k·-s 인자와 실행 방식은 원본 명령과 같다.
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PYTEST_ARGS = [
    "tests/test_ch11_distribution.py",
    "-k", "test_spec_output_matches_target_distribution",
    "-s",
]


def _chi2_from_pytest_output(text: str) -> float | None:
    """pytest -s 출력에서 chi2 키 JSON 객체를 찾는다.

    -s 출력은 pytest가 시험 파일 경로 접두사를 붙일 수 있으므로
    ("tests/test_ch11_distribution.py {...}") 줄의 첫 "{"부터 파싱한다.
    """
    for line in text.splitlines():
        start = line.find("{")
        if start < 0:
            continue
        try:
            obj = json.loads(line[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "chi2" in obj:
            return obj["chi2"]
    return None


def main() -> int:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", *PYTEST_ARGS],
        cwd=ROOT, capture_output=True, text=True,
    )
    # 시험이 낸 chi2·p_value 줄을 그대로 통과시킨다(가독성). value 줄은 그 뒤에 온다.
    sys.stdout.write(result.stdout)
    if result.returncode != 0:
        sys.stderr.write(result.stderr)
        return result.returncode
    chi2 = _chi2_from_pytest_output(result.stdout)
    if chi2 is None:
        sys.stderr.write("chi2 키 JSON 줄을 시험 출력에서 찾지 못했다\n")
        return 1
    print(json.dumps({"value": chi2}))
    return 0


if __name__ == "__main__":
    sys.exit(main())