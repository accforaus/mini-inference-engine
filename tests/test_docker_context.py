from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# 비밀·로컬 환경은 빌드 컨텍스트에서 빼야 한다(COPY . .는 git 추적 여부와 무관하다).
# 실제로 이미지에 안 들어가는지는 scripts/check_docker_context.sh가 더미 파일로 확인한다(CI 단계 1b).
REQUIRED = [".env", ".env.*", "secrets/", ".venv/"]


def test_dockerignore_lists_secret_patterns():
    lines = {ln.strip() for ln in (ROOT / ".dockerignore").read_text().splitlines()}
    for pattern in REQUIRED:
        assert pattern in lines, pattern


def test_context_probe_script_covers_patterns():
    script = (ROOT / "scripts" / "check_docker_context.sh").read_text()
    for probe in ("/app/.env", "/app/.env.probe", "/app/secrets", "/app/.venv/probe.txt"):
        assert probe in script, probe
