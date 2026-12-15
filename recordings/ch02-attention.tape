# ch02 장면: 어텐션과 HF 대조.
# lab 컨테이너에서 실습 명령(설계서 2.5절 실습 표 ch02)을 그대로 돌린다.
Output recordings/out/ch02-attention.webm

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

# 1단계: HF 대조 시험. 레이어별 최대 절대 오차를 출력하고 통과한다.
Type "uv run pytest tests/test_ch02_model_vs_hf.py -v"
Enter
Sleep 2s

# 2단계: 우리 엔진으로 생성. ch01(Transformers 순전파)과 같은 토큰열이 나온다.
Type "uv run mie generate --engine mie --model HuggingFaceTB/SmolLM2-135M --prompt 'The capital of France is' --temperature 0"
Enter
Sleep 2s

# 3단계: 어텐션 가중치 표. 행 합이 1이다.
Type "uv run mie attn-dump --model HuggingFaceTB/SmolLM2-135M --prompt 'Hi' --layer 0 --head 0"
Enter
Sleep 1s
Screenshot recordings/out/ch02-attention.png
Sleep 2s