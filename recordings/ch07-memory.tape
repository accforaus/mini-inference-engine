# ch07 장면: GPU 메모리 예산 계획과 단계별 메모리 표.
# lab 컨테이너에서 ch07 실습 명령을 그대로 돌린다.
Output recordings/out/ch07-memory.webm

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

# 표 출력 디렉터리(컨테이너 안의 임시 경로).
Type "mkdir -p /tmp/tables && export EVIDENCE_TABLE_DIR=/tmp/tables"
Enter
Sleep 500ms

# 1단계: Qwen3-8B 24GiB 가상 예산 계획. config.json만 받는다.
Type "uv run mie plan --model Qwen/Qwen3-8B --budget 24GiB --util 0.9 --dtype bf16 --config-only"
Enter
Sleep 2s

# 2단계: SmolLM2-135M 2GiB 예산 계획.
Type "uv run mie plan --model HuggingFaceTB/SmolLM2-135M --budget 2GiB"
Enter
Sleep 2s
Screenshot recordings/out/ch07-memory.png
Sleep 2s

# 3단계: CPU에서 적재·prefill·decode 단계별 프로세스 메모리와 계획값 비교.
Type "uv run mie bench memory --model HuggingFaceTB/SmolLM2-135M --seq 1024"
Enter
Sleep 3s

# 4단계: ch07 시험. 모두 통과해야 한다.
Type "uv run pytest tests/test_ch07_memory.py -q"
Enter
Sleep 2s
