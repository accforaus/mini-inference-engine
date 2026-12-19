# ch08 장면 1: 오프라인 트레이스 재생에서 요청이 들어오고 끝나는 로그.
Output recordings/out/ch08-offline-serving.webm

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

Type "uv run mie trace make --seed 0 --rate 2 --n 64 --len-dist lognormal --out bench/traces/ch08.jsonl"
Enter
Sleep 1s
Type "uv run mie serve --offline --trace bench/traces/ch08.jsonl --scheduler static --max-batch 8"
Enter
Sleep 2s
Screenshot recordings/out/ch08-offline-serving.png
Sleep 2s
