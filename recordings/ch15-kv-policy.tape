# ch15 장면: full, window, sink-window의 남은 KV 블록과 위치 재부여를 비교한다.
Output recordings/out/ch15-kv-policy.webm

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

Type "uv run mie generate --threads 4 --kv-policy full,window,sink-window --window 16 --sinks 2 --max-new-tokens 63 --json"
Enter
Sleep 240s
Screenshot recordings/out/ch15-kv-policy.png
Sleep 2s

Type "uv run mie eval ppl --threads 4 --lengths 32,64 --kv-policy full,window,sink-window --window 16 --sinks 2 --json"
Enter
Sleep 240s

Type "uv run pytest tests/test_ch15_kv_policy.py -q"
Enter
Sleep 180s
