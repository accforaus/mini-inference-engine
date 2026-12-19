# ch14 장면: 정규식 제약 생성과 제약 유무별 TPOT 표.
# lab 컨테이너에서 ch14 실습 명령을 그대로 돌린다.
Output recordings/out/ch14-structured-output.webm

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

# 1단계: 정규식 제약 생성. 제약 유무별 형식 일치율과 시작 상태의 허용 토큰 표가 나온다.
Type "uv run mie generate --regex \"[0-9]+\""
Enter
Sleep 240s
Screenshot recordings/out/ch14-structured-output.png
Sleep 2s

# 2단계: ch14 시험. 모두 통과해야 한다(마지막 시험은 모델을 읽어 조금 더 걸린다).
Type "uv run pytest tests/test_ch14_fsm.py -q"
Enter
Sleep 180s

# 3단계: 제약 유무별 TPOT 표. 트레이스 파일 bench/traces/ch08.jsonl은 ch08-lab
# 브랜치의 산출물이라 이 브랜치 저장소에는 없다. 그 파일이 있는 사본에서 녹화한다.
Type "uv run mie bench structured --trace bench/traces/ch08.jsonl"
Enter
Sleep 600s