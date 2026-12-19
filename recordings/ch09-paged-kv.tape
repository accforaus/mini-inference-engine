# ch09 장면: 연속·paged KV 할당 비교와 fork 시뮬레이터.
# 컨테이너 안에서 ch09 실습 명령을 그대로 돌린다. 녹화와 meta 생성은 이 파일만으로 하지 않는다.
Output recordings/out/ch09-paged-kv.webm

Set Shell "bash"
Set FontFamily "Noto Sans Mono CJK KR"
Set FontSize 20
Set Width 1000
Set Height 600
Set Padding 20
Set TypingSpeed 60ms
Set Theme "Dracula"

# 녹화 전용 프롬프트와 작업 디렉터리를 고정한다.
Hide
Type "export PS1='lab$ ' && cd /app && clear"
Enter
Sleep 300ms
Show

# 1단계: 같은 KV 예산에서 연속 할당의 요약을 낸다.
Type "uv run mie serve --offline --trace bench/traces/ch08.jsonl --kv contiguous --kv-budget 256MiB"
Enter
Sleep 3s

# 2단계: paged 할당과 블록 크기를 바꾼 요약을 낸다.
Type "uv run mie serve --offline --trace bench/traces/ch08.jsonl --kv paged --block-size 16 --kv-budget 256MiB"
Enter
Sleep 3s
Screenshot recordings/out/ch09-paged-kv.png
Sleep 2s

# 3단계: fork 전후 블록 표와 참조 횟수를 낸다.
Type "uv run mie kv-sim --scenario fork --samples 4"
Enter
Sleep 2s

# 4단계: allocator와 paged equivalence 시험이 모두 통과해야 한다.
Type "uv run pytest tests/test_ch09_allocator.py tests/test_ch09_paged_equivalence.py -q"
Enter
Sleep 3s
