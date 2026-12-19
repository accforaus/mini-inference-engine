# ch06 장면: 타일 어텐션 정확성과 메모리·시간 표.
# CPU 컨테이너에서 ch06 실습 명령을 돌린다.
Output recordings/out/ch06-tiled-attention.webm

Set Shell "bash"
Set FontFamily "Noto Sans Mono CJK KR"
Set FontSize 20
Set Width 1000
Set Height 600
Set Padding 20
Set TypingSpeed 60ms
Set Theme "Dracula"

# 개인 경로와 호스트명이 화면에 나오지 않게 한다.
Hide
Type "export PS1='lab$ ' && cd /app && clear"
Enter
Sleep 300ms
Show

# 1단계: 타일 구현과 순진한 구현의 최대 절대 오차.
Type "uv run mie attn-check --seq 256 --block 32 --causal"
Enter
Sleep 3s

# 2단계: 시퀀스 길이별 최대 메모리와 실행 시간.
Type "uv run mie bench attn-memory --seq 256,512,1024,2048 --impl naive,tiled"
Enter
Sleep 5s
Screenshot recordings/out/ch06-tiled-attention.png
Sleep 2s

# 3단계: online softmax 갱신 표.
Type "uv run mie attn-trace --seq 8 --block 2"
Enter
Sleep 2s

# 4단계: ch06 시험. 모두 통과해야 한다.
Type "uv run pytest tests/test_ch06_tiled.py -q"
Enter
Sleep 3s
