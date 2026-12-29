# ch15 장면: 합성 passkey 입력에서 길이와 RoPE 스케일별 정답률을 본다.
Output recordings/out/ch15-longctx-passkey.webm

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

Type "uv run mie eval passkey --threads 4 --lengths 64,128 --rope-scaling none,linear,yarn --kv-policy full --cases 2 --original-context 32 --json"
Enter
Sleep 240s
Screenshot recordings/out/ch15-longctx-passkey.png
Sleep 2s

Type "uv run pytest tests/test_ch15_rope.py -q"
Enter
Sleep 120s
