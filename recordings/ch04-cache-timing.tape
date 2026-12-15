# ch04 장면: KV 캐시 유무의 단계 시간 비교(첫 글 범위).
# lab 컨테이너에서 실습 명령(설계서 2.5절 실습 표 ch04)을 그대로 돌린다.
# 설치본 CLI는 --timing을 --table-out과 세트로만 받는다(mie/cli.py 635행)라
# 표 파일 이름을 붙이고, 표는 EVIDENCE_TABLE_DIR 아래에 써진 뒤 cat으로 화면에 낸다.
Output recordings/out/ch04-cache-timing.webm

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

# 표 출력 디렉터리(컨테이너 안의 임시 경로).
Type "mkdir -p /tmp/tables && export EVIDENCE_TABLE_DIR=/tmp/tables"
Enter
Sleep 500ms

# 1단계: KV 캐시 바이트 공식. 항별 값과 합계가 나온다.
Type "uv run mie kv-bytes --model HuggingFaceTB/SmolLM2-135M --seq 1024 --batch 1 --dtype bf16"
Enter
Sleep 1s

# 2단계: 생성 후 공식값과 실제 cache.nbytes. 두 값이 같다.
Type "uv run mie generate --model HuggingFaceTB/SmolLM2-135M --cache --max-new-tokens 64 --report-kv"
Enter
Sleep 1s
Screenshot recordings/out/ch04-cache-timing.png
Sleep 2s

# 3단계: 캐시 유무 단계 시간. 캐시 없는 쪽은 위치에 따라 늦어진다.
Type "uv run mie generate --model HuggingFaceTB/SmolLM2-135M --no-cache --timing --table-out nocache.json"
Enter
Sleep 1s
Type "uv run mie generate --model HuggingFaceTB/SmolLM2-135M --cache --timing --table-out cache.json"
Enter
Sleep 1s
Type "cat /tmp/tables/nocache.json"
Enter
Sleep 2s
Type "cat /tmp/tables/cache.json"
Enter
Sleep 2s

# 4단계: ch04 시험. 모두 통과해야 한다.
Type "uv run pytest tests/test_ch04_kv_equivalence.py tests/test_ch04_kv_bytes.py -q"
Enter
Sleep 2s