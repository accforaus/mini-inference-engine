"""고정 프롬프트. mie generate --prompt의 기본값이다.

ch01·ch04의 모든 CPU 레코드 명령은 --prompt를 주지 않고 이 값을 쓴다.
P = 10토큰(SmolLM2-135M 토크나이저, BOS 없음). 시험이 토크나이저로 다시 센다
(test_fixed_prompt_token_count). fp32·bf16 greedy 64토큰 안에 eos가 없다
(test_fixed_prompt_no_eos_within_64).
"""

FIXED_PROMPT = "KV caching speeds up autoregressive decoding because"
FIXED_PROMPT_TOKENS = 10