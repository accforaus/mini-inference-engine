# ch13 장면: 가중치 양자화 오차 표와 예산에 따른 문맥·동시 요청 수 계산.
# lab 컨테이너에서 ch13 실습 명령을 그대로 돌린다.
Output recordings/out/ch13-quant.webm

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

# 1단계: 가중치 RTN 양자화. 그룹별 스케일과 양자화 오차 표가 나온다.
Type "uv run mie quantize --scheme int8-rtn --group-size 128"
Enter
Sleep 2s
Screenshot recordings/out/ch13-quant.png
Sleep 2s

# 2단계: 같은 예산에서 KV dtype을 바꿨을 때 문맥과 동시 요청 수가 바뀐다.
Type "uv run mie plan --config tests/fixtures/configs/qwen3-8b/config.json --budget 24GiB --util 0.9 --kv-dtype int8 --config-only"
Enter
Sleep 2s

# 3단계: ch13 시험. 모두 통과해야 한다.
Type "uv run pytest tests/test_ch13_quantization.py tests/test_ch13_memory_budget.py -q"
Enter
Sleep 2s
