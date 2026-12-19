# ch10 장면 2: 긴 프롬프트 부하에서 chunked prefill 켜기와 끄기의 TTFT·ITL 요약을 나란히 본다.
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
Type "export PS1='lab$ ' && cd /app && clear"
Enter
Sleep 300ms
Show

Type "uv run mie trace make --seed 0 --long-prompt-ratio 0.1 --long-prompt-len 2048 --n 64 --out bench/traces/ch10-long.jsonl"
Enter
Sleep 1s
Type "uv run mie serve --offline --trace bench/traces/ch10-long.jsonl --kv paged --chunked-prefill --token-budget 256"
Enter
Sleep 2s
Type "uv run mie serve --offline --trace bench/traces/ch10-long.jsonl --kv paged"
Enter
Sleep 2s
Screenshot recordings/out/ch10-chunked-prefill.png
Sleep 2s