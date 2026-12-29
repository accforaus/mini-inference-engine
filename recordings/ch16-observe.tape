# ch16 장면: /metrics 응답과 도착률 스윕 표를 읽는다(첫 글 범위).
# lab 컨테이너에서 ch16 실습 명령을 그대로 돌린다. 트레이스 파일은 ch08 산출물이라
# bench/traces/ch08.jsonl을 미리 복사해 두어야 한다(README 「재현」 절의 mkdir 참고).
# 서버는 이 셸에서 백그라운드로 띄우고 끝날 때 작업 번호(%1)로 내린다.
Output recordings/out/ch16-observe.webm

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

# 1단계: 서버를 띄우고(지표 켬) /metrics 응답 앞부분을 읽는다.
# lab 이미지에 curl이 없으므로 같은 HTTP GET을 python3 urllib로 읽는다.
Type "uv run mie serve --http --metrics --port 8000 > /tmp/serve.log 2>&1 & sleep 2"
Enter
Sleep 3s
Type "python3 -c 'import urllib.request as u; print(u.urlopen(\"http://localhost:8000/metrics\").read().decode()[:800])'"
Enter
Sleep 3s
Screenshot recordings/out/ch16-observe.png
Sleep 2s

# 2단계: ch08 트레이스를 개방 루프로 재생한다. 요청은 도착 시각에 나가므로
# 서버가 바빠져도 재생은 밀리지 않는다(오류 요청은 결과 표에 오류로 남는다).
Type "uv run mie loadgen --trace bench/traces/ch08.jsonl --url http://localhost:8000"
Enter
Sleep 90s

# 3단계: 도착률 스윕. 9열 표에서 대기열·TTFT·errors를 읽는다.
Type "mkdir -p /tmp/tables && EVIDENCE_TABLE_DIR=/tmp/tables uv run python bench/run_ch16_saturation.py --trials 5 --table-out ch16_saturation.json"
Enter
Sleep 1100s

# 4단계: ch16 시험. 모두 통과해야 한다.
Type "uv run pytest tests/test_ch16_metrics.py tests/test_ch16_loadgen.py -q"
Enter
Sleep 15s

# 띄운 서버는 작업 번호로 내린다(프로세스 이름을 찾아 끄지 않는다).
Type "kill %1"
Enter
Sleep 1s