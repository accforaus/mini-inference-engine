"""decode 한 단계의 순전파 FLOPs와 일반 행렬곱 비용. 행렬곱만 센다.

`matmul_flops`·`matmul_bytes`는 모양 (m, n, k)와 원소 바이트만 받는 ch03 벤치용 순수 함수다.

`model_forward_flops`의 입력 `cfg_like`는 다음 정수 필드를 가진 객체다(이름이 같으면 어떤 객체든 된다):
`n_layers`, `hidden_size`, `num_attention_heads`, `num_key_value_heads`, `head_dim`,
`intermediate_size`, `vocab_size`. `tie_word_embeddings`는 읽지 않는다: lm_head는
묶인 임베딩이어도 매 토큰 실행되므로 항상 센다.
"""

__all__ = ["model_forward_flops", "matmul_flops", "matmul_bytes"]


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
                  Kaplan Table 1의 Attention (Mask) 항은 2·n_layer·n_ctx·d_attn뿐이며, 그 항이 무엇을 센 값인지는 설명하지 않는다.
                  이 함수는 decode 한 단계에서 QKᵀ와 AV를 모두 세므로 attention을 4·n_layer·n_ctx·d_attn으로 센다(d_attn = H_q · head_dim, d_model이 아니다).
                  현재 토큰을 포함한 위치 0..n_ctx-1의 정확한 평균 키 수는 (n_ctx+1)/2이므로
                  QKᵀ+AV 위치 평균은 2·n_layer·(n_ctx+1)·d_attn이다. n_ctx가 큰 값일 때
                  n_ctx/2로 leading-order 근사하면 QKᵀ+AV 위치 평균은
                  2·n_layer·n_ctx·d_attn이 되어 Table 1의 Attention (Mask) 항과 같다.
                  위 계산은 위치 평균 값이며, decode 한 단계의 값과 구분한다.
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


def _check_dim(name: str, value: object) -> int:
    # bool은 int의 하위형이라 따로 막는다.
    if type(value) is not int:
        raise TypeError(f"{name}는 int여야 한다: {value!r}")
    if value < 1:
        raise ValueError(f"{name}는 1 이상이어야 한다: {value}")
    return value


def matmul_flops(m: int, n: int, k: int) -> int:
    """C(m×n) = A(m×k)·B(k×n)의 FLOPs: 2MNK. 곱셈-덧셈 하나를 2 FLOPs로 센다."""
    for name, value in (("m", m), ("n", n), ("k", k)):
        _check_dim(name, value)
    return 2 * m * n * k


def matmul_bytes(m: int, n: int, k: int, elem_bytes: int) -> int:
    """C(m×n) = A(m×k)·B(k×n)이 주 메모리와 계산 단위 사이에서 움직이는 바이트 수: (MK + KN + MN)·b.

    A·B·C를 한 번씩만 왕복한다고 세는다(재사용·타일링으로 줄어든 양은 세지 않는다).
    """
    for name, value in (("m", m), ("n", n), ("k", k), ("elem_bytes", elem_bytes)):
        _check_dim(name, value)
    return (m * k + k * n + m * n) * elem_bytes