# ch01 장면: 토큰 생성과 샘플링.
# lab 컨테이너에서 ch01 실습 명령을 그대로 돌린다.
# 녹화 항목의 --stream은 CLI에 없는 옵션이라 빼고 --show-ids만 쓴다(tests/test_record_tapes.py가 고정).
Output recordings/out/ch01-tokens.webm

Set Shell "bash"
Set FontFamily "Noto Sans Mono CJK KR"
Set FontSize 20
Set Width 1000
Set Height 600
Set Padding 20
Set TypingSpeed 60ms
Set Theme "Dracula"

# 녹화 전용 프롬프트. 개인 경로와 호스트명은 화면에 나오게 하지 않는다.
Hide
Type "export PS1='lab$ ' && cd /app && clear"
Enter
Sleep 300ms
Show

# 1단계: greedy 생성. 생성 토큰마다 id와 문자열이 한 줄씩 나온다.
Type "uv run mie generate --model HuggingFaceTB/SmolLM2-135M --prompt 'The capital of France is' --temperature 0 --seed 0 --show-ids"
Enter
# generate는 약 10초 걸린다. 포스터에 완료된 출력이 보이게 12초 뒤 찍는다.
Sleep 12s
Screenshot recordings/out/ch01-tokens.png
Sleep 1s

# 2단계: 온도 1에서 seed 0과 seed 1. seed마다 다른 출력이 나온다.
Type "uv run mie generate --model HuggingFaceTB/SmolLM2-135M --prompt 'The capital of France is' --temperature 1 --seed 0 --show-ids"
Enter
Sleep 1s
Type "uv run mie generate --model HuggingFaceTB/SmolLM2-135M --prompt 'The capital of France is' --temperature 1 --seed 1 --show-ids"
Enter
Sleep 2s

# 3단계: ch01 시험. 모두 통과해야 한다.
Type "uv run pytest tests/test_ch01_sampling.py tests/test_ch01_generate.py -q"
Enter
Sleep 2s