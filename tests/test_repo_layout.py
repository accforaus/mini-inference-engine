from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_traces_dir_is_tracked():
    # 없으면 `-v "$PWD/bench/traces:..."`가 클론 안에 root 소유 폴더를 만들어 이후 checkout을 깨뜨린다.
    assert (ROOT / "bench" / "traces" / ".gitkeep").is_file()


def test_readme_prestep_creates_host_dirs():
    assert 'mkdir -p "$HOME/.cache/huggingface" bench/traces' in (ROOT / "README.md").read_text()
