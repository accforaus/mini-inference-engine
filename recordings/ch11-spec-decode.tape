# ch11 장면: 투기적 디코딩 greedy 생성과 γ별 수용률 표.
# lab 컨테이너에서 ch11 실습 명령을 그대로 돌린다.
Output recordings/out/ch11-spec-decode.webm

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

# 1단계: greedy 투기적 생성. 끝에 수용률·검증당 토큰 수·tokens/s가 나온다.
Type "uv run mie generate --model HuggingFaceTB/SmolLM2-360M --draft-model HuggingFaceTB/SmolLM2-135M --gamma 4 --temperature 0 --stats"
Enter
Sleep 90s
Screenshot recordings/out/ch11-spec-decode.png
Sleep 2s

# 2단계: 온도 1, 회차 seed와 수용률 범위를 포함한 γ별 표.
Type "python bench/run_ch11_spec.py --gammas 2,4,8 --temps 1 --trials 2 --max-new-tokens 16 --json --main acceptance --table-out ch11_acceptance.json"
Enter
Sleep 180s

# 4단계: ch11 시험. 엔진 전체 분포와 greedy 동등성도 함께 통과해야 한다.
Type "uv run pytest tests/test_ch11_distribution.py tests/test_ch11_engine_distribution.py tests/test_ch11_greedy.py -q"
Enter
Sleep 120s