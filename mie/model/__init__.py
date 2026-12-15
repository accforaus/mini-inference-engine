"""엔 모델(토치). ch01의 HF 순전파를 대신하는 우리 구현이다.

범위는 Llama 구조(SmolLM2-135M)다. Qwen3 최소 분기(헤드별 q_norm/k_norm, 명시 head_dim,
묶이지 않은 LM head)는 ch04에서 더했다(F55). 다른 Qwen 계열 분기는 ch05에서 다룬다.
"""