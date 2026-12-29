# ch10 장면 2: mixed 트레이스의 예산별 ITL·TTFT와 shared 트레이스의 네 조건 비교를 기록한다.
Output recordings/out/ch10-chunked-prefill.webm

Set Shell "bash"
Set FontFamily "Noto Sans Mono CJK KR"
Set FontSize 20
Set Width 1000
Set Height 600
Set Padding 20
Set TypingSpeed 60ms
Set Theme "Dracula"

Hide
Type "export PS1='lab$ ' && cd /app && clear && mkdir -p recordings/out && export EVIDENCE_TABLE_DIR=recordings/out"
Enter
Sleep 300ms
Show

Type "uv run python bench/run_ch10_chunked.py --mode budget-combined --table-kind itl --budgets 512,256,64 --trials 5 --trace bench/traces/ch10-long-mixed.jsonl --utilization 0.6 --table-out ch10_itl_budget.json"
Enter
Sleep 2s
Type "cat recordings/out/ch10_itl_budget.json"
Enter
Sleep 2s
Type "uv run python bench/run_ch10_chunked.py --mode budget-combined --table-kind ttft --budgets 512,256,64 --trials 5 --trace bench/traces/ch10-long-mixed.jsonl --utilization 0.6 --table-out ch10_ttft_long.json"
Enter
Sleep 2s
Type "cat recordings/out/ch10_ttft_long.json"
Enter
Sleep 2s
Type "uv run python bench/run_ch10_chunked.py --mode prefix-chunked --trials 5 --trace bench/traces/ch10-long-shared.jsonl --utilization 0.6 --table-out ch10_prefix_chunked.json"
Enter
Sleep 2s
Type "cat recordings/out/ch10_prefix_chunked.json"
Enter
Sleep 2s
Screenshot recordings/out/ch10-chunked-prefill.png
Sleep 2s
