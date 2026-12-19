# ch08 장면 2: 두 스케줄러의 요약 표를 나란히 본다.
Output recordings/out/ch08-scheduler-compare.webm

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

Type "uv run mie serve --offline --trace bench/traces/ch08.jsonl --scheduler static --max-batch 8"
Enter
Sleep 2s
Type "uv run mie serve --offline --trace bench/traces/ch08.jsonl --scheduler continuous --max-batch 8"
Enter
Sleep 2s
Screenshot recordings/out/ch08-scheduler-compare.png
Sleep 2s
