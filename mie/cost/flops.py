"""decode 한 단계의 순전파 FLOPs. 행렬곱만 센다.

`model_forward_flops`의 입력 `cfg_like`는 다음 정수 필드를 가진 객체다(이름이 같으면 어떤 객체든 된다):
`n_layers`, `hidden_size`, `num_attention_heads`, `num_key_value_heads`, `head_dim`,
`intermediate_size`, `vocab_size`. `tie_word_embeddings`는 읽지 않는다: lm_head는
묶인 임베딩이어도 매 토큰 실행되므로 항상 센다.
"""

__all__ = ["model_forward_flops"]


def model_forward_flops(cfg_like, *, n_ctx: int) -> dict[str, int]:
    """decode 한 단계(새 토큰 하나)의 순전파 FLOPs. 곱셈-덧셈 하나를 2 FLOPs로 센다. 행렬곱만 센다.
    n_ctx: 그 단계에서 새 토큰이 보는 키 수. 현재 토큰을 포함한다(위치 t, 0부터, 이면 n_ctx = t + 1).
           여기서 t는 그 단계에 넣는(K·V를 캐시에 쓰는) 입력 토큰의 위치다.
           지연 표의 position = q인 행과 같은 단계는 입력 위치가 q-1이므로 n_ctx = q.
    돌려주는 키:
      '2N'        2 · N. N = 레이어마다 q·k·v·o 투영과 MLP 3개의 가중치 수 합(L·(h·H_q·d + 2·h·H_kv·d + H_q·d·h + 3·h·I)).
                  norm, 임베딩, LM head는 넣지 않는다. bias가 있으면 넣지 않는다(원소별 연산). 구성값으로 직접 센다(Kaplan N 근사식은 쓰지 않는다).
      'lm_head'   2 · h · V. 묶인 임베딩이어도 매 토큰 실행되므로 센다.
      'attention' 4 · L · n_ctx · H_q · d. QKᵀ(2·L·n_ctx·H_q·d)와 AV(같은 크기)를 모두 센 직접값(Chinchilla 부록 F 방식).
                  Kaplan Table 1의 2·n_layer·n_ctx·d_attn은 QKᵀ만 센 값으로 이 항의 절반이다. d_attn = H_q · d(head_dim)이고 d_model이 아니다.
      'total'     세 항의 합.
    RoPE, softmax, SwiGLU 원소별 곱, norm 연산은 넣지 않는다(Kaplan Table 1의 sub-leading 처리와 같다)."""
    if n_ctx < 1:
        raise ValueError(f"n_ctx는 1 이상이어야 하다(받은 것: {n_ctx})")
    n_layers = cfg_like.n_layers
    hidden_size = cfg_like.hidden_size
    n_heads_q = cfg_like.num_attention_heads
    n_heads_kv = cfg_like.num_key_value_heads
    head_dim = cfg_like.head_dim
    intermediate_size = cfg_like.intermediate_size
    vocab_size = cfg_like.vocab_size

    n = n_layers * (
        hidden_size * n_heads_q * head_dim          # q 투영
        + 2 * hidden_size * n_heads_kv * head_dim   # k, v 투영
        + n_heads_q * head_dim * hidden_size        # o 투영
        + 3 * hidden_size * intermediate_size       # MLP 3개
    )
    two_n = 2 * n
    lm_head = 2 * hidden_size * vocab_size
    attention = 4 * n_layers * n_ctx * n_heads_q * head_dim
    return {
        "2N": two_n,
        "lm_head": lm_head,
        "attention": attention,
        "total": two_n + lm_head + attention,
    }