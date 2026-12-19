# ch05 장면: prefill·decode 지표와 단계 비용 표.
# lab 컨테이너에서 ch05 실습 명령을 그대로 돌린다.
Output recordings/out/ch05-phases.webm

Set Shell "bash"
Set FontFamily "Noto Sans Mono CJK KR"
Set FontSize 20
Set Width 1000
Set Height 600
Set Padding 20
Set TypingSpeed 60ms
Set Theme "Dracula"

Hide
Type "export PS1='lab$ ' && cd /app && clear"
Enter
Sleep 300ms
Show

Type "mkdir -p /tmp/tables && export EVIDENCE_TABLE_DIR=/tmp/tables"
Enter
Sleep 500ms

# 1단계: 프롬프트 길이별 TTFT·TPOT 표.
Type "uv run mie bench phases --model HuggingFaceTB/SmolLM2-135M --prompt-lens 32,128 --max-new-tokens 4 --repeat 1 --warmup 0 --table-out ch05_phases.json"
Enter
Sleep 2s
Type "cat /tmp/tables/ch05_phases.json"
Enter
Sleep 2s

# 2단계: same prompt length에서 배치별 TPOT·처리량.
Type "uv run mie bench phases --model HuggingFaceTB/SmolLM2-135M --batch 1,2,4 --prompt-lens 128 --max-new-tokens 4 --repeat 1 --warmup 0 --table-out ch05_batch.json"
Enter
Sleep 2s
Type "cat /tmp/tables/ch05_batch.json"
Enter
Sleep 2s

# 3단계: prefill·decode FLOPs·바이트·연산 강도.
Type "uv run mie cost phases --model HuggingFaceTB/SmolLM2-135M --prompt-len 128 --table-out ch05_cost.json"
Enter
Sleep 2s
Type "cat /tmp/tables/ch05_cost.json"
Enter
Sleep 2s

# 4단계: 지표·모델 분기 시험.
Type "uv run pytest tests/test_ch05_metrics.py tests/test_ch05_variants_tiny.py -q"
Enter
Sleep 2s
