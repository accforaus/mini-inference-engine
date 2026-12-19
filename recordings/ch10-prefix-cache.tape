# ch10 장면 1: 공통 앞부분 트레이스 재생에서 요청별 적중 블록 수 로그와 요약을 본다.
Output recordings/out/ch10-prefix-cache.webm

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

Type "uv run mie trace make --seed 0 --shared-prefix-ratio 0.8 --n 64 --out bench/traces/ch10-prefix.jsonl"
Enter
Sleep 1s
Type "uv run mie serve --offline --trace bench/traces/ch10-prefix.jsonl --kv paged --prefix-cache"
Enter
Sleep 2s
Screenshot recordings/out/ch10-prefix-cache.png
Sleep 2s