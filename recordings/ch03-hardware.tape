# ch03 장면: CPU와 GPU 연산 구조의 CPU 측정.
# lab 컨테이너에서 실습 명령(설계서 2.5절 실습 표 ch03)을 그대로 돌린다.
Output recordings/out/ch03-hardware.webm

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

# 1단계: 환경 정보. CPU 모델, 코어 수, L1/L2/LLC 크기.
Type "uv run mie env"
Enter
Sleep 2s

# 2단계: 복사 대역폭 표.
Type "uv run mie bench bandwidth"
Enter
Sleep 2s

# 3단계: GEMM 스윕. M별 행이 한 줄씩 나온다.
Type "uv run mie bench gemm --sweep --size-mode llc"
Enter
Sleep 1s
Screenshot recordings/out/ch03-hardware.png
Sleep 2s

# 4단계: ch03 시험. 모두 통과해야 한다.
Type "uv run pytest tests/test_ch03_cost.py tests/test_ch03_harness.py -q"
Enter
Sleep 2s