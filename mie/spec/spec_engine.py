"""초안·검증 루프와 대상 KV 캐시 되감기(ch11, Leviathan et al. 2022).

라운드 구조:
1. 초안: 초안 모델이 자체 KV 캐시로 γ개를 제안하고 위치별 분포 q_i를 기록한다.
2. 검증: 대상 모델이 γ개 초안 토큰을 한 번의 순전파로 검증한다. 위치 i의
   대상 분포 p_i는 p_0이 라운드 앞의 대기 분포이고, p_i(i >= 1)는 검증
   순전파의 i번째 출력이다(검증 순전파의 j번째 출력은 d_j 다음 위치의 분포다).
3. 수용-거절: d_i를 min(1, p_i[d_i]/q_i[d_i])로 수용한다. 위치 i에서 거절하면
   두 캐시를 길이 L+i까지 되긴 뒤 replacement를 norm(max(0, p_i-q_i))에서
   뽑아 양쪽 캐시에 붙인다. 전부 수용되면 마지막 대상 분포에서 bonus 토큰을
   뽑아 양쪽 캐시에 붙인다.

온도는 두 모델에 같은 값을 적용한다. temperature 0이면 p·q가 점 질량이
되어 greedy 특수 사례(초안 == 대상 argmax면 수용)가 같은 코드 path로
돌아간다.

캐시 불변식: 라운드 시작 시 두 캐시 모두 프롬프트+확정 토큰(길이 L)을
담고, 다음 위치의 대상 분포 p와 초안 분포 q가 대기 상태다. 토큰을 한 개
붙일 때마다 두 캐시 길이는 같은 값을 유지한다.
"""

import time
from dataclasses import dataclass

import torch
from torch import Tensor

from mie.generate import _sync_if_cuda
from mie.sampling import sample_index
from mie.spec.draft import draft_probabilities, propose_draft
from mie.spec.verify import accept_reject
from sim.prng import Mulberry32

__all__ = ["SpecResult", "spec_generate"]


@dataclass
class SpecResult:
    new_ids: list[int]          # 생성된 토큰(prompt 제외)
    rounds: int                 # 검증 순전파 수(라운드 수)
    proposed: int               # 제안된 초안 토큰 수
    accepted: int               # 수용된 초안 토큰 수(bonus·replacement는 포함하지 않는다)
    wall_ns: int                # 전체 생성 시간

    @property
    def acceptance(self) -> float:
        """수용률 α = 수용 토큰 / 제안 토큰."""
        return self.accepted / self.proposed if self.proposed else 0.0

    @property
    def tokens_per_verify(self) -> float:
        """검증 한 번당 생성 토큰 수의 실측치."""
        return len(self.new_ids) / self.rounds if self.rounds else 0.0

    @property
    def tokens_per_s(self) -> float:
        return len(self.new_ids) / (self.wall_ns / 1e9) if self.wall_ns > 0 else 0.0


def spec_generate(
    target_model,
    target_cache,
    draft_model,
    draft_cache,
    prompt_ids: list[int],
    *,
    gamma: int,
    temperature: float,
    seed: int = 0,
    max_new_tokens: int = 1,
    eos_id: int | None = None,
    device="cpu",
) -> SpecResult:
    """투기적 디코딩으로 생성한다.

    두 모델은 같은 토크나이저의 모델을 써야 한다(CLI에서 확인한다).
    캐시는 비어 있는 상태로 받는다(프롬프트 prefill은 이 함수가 한다).
    max_new_tokens개를 넘지 않고, eos_id를 주면 eos에서 멈춘다.
    """
    if gamma < 1:
        raise ValueError(f"gamma는 1 이상이어야 하다: {gamma}")
    if temperature < 0:
        raise ValueError(f"온도는 0 이상이어야 하다: {temperature}")
    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens는 1 이상이어야 하다: {max_new_tokens}")
    rng = Mulberry32(seed)

    start = time.perf_counter_ns()
    ids = torch.tensor([list(prompt_ids)], device=device)
    with torch.no_grad():
        # prefill: 두 캐시에 프롬프트를 넣고 다음 위치의 분포를 대기 상태로 만든다.
        t_logits = target_model(ids, cache=target_cache, start_pos=0)
        pending_p = draft_probabilities(t_logits[0, -1], temperature)
        d_logits = draft_model(ids, cache=draft_cache, start_pos=0)
        pending_q = draft_probabilities(d_logits[0, -1], temperature)

    new_ids: list[int] = []
    rounds = 0
    proposed = 0
    accepted = 0

    def stop_after(token: int) -> bool:
        new_ids.append(token)
        if len(new_ids) >= max_new_tokens:
            return True
        return eos_id is not None and token == eos_id

    while len(new_ids) < max_new_tokens:
        proposal, pending_q = propose_draft(
            draft_model, draft_cache, gamma=gamma, pending_q=pending_q,
            temperature=temperature, rng=rng, device=device,
        )
        proposed += gamma
        rounds += 1
        # 검증: γ개 초안 토큰을 한 번에 넣는다. 출력 j는 d_j 다음 위치의 대상 분포다.
        draft_ids = torch.tensor([proposal.tokens], device=device)
        with torch.no_grad():
            v_logits = target_model(draft_ids, cache=target_cache,
                                    start_pos=target_cache.seq_len)
        p_rows: list[Tensor] = [pending_p]
        p_rows += [draft_probabilities(v_logits[0, j], temperature)
                   for j in range(gamma - 1)]

        accepted_tokens, replacement = accept_reject(
            p_rows, proposal.q_rows, proposal.tokens, rng)
        accepted += len(accepted_tokens)

        done = False
        if len(accepted_tokens) == gamma:
            # 전부 수용: 제안 토큰을 확정하고 bonus를 뽑아 양쪽 캐시에 붙인다.
            for token in proposal.tokens:
                if stop_after(token):
                    done = True
                    break
            if not done:
                bonus_p = draft_probabilities(v_logits[0, -1], temperature)
                bonus = sample_index(bonus_p, rng.next_float())
                pending_p, pending_q = _append_both(
                    target_model, target_cache, draft_model, draft_cache,
                    bonus, temperature, device)
                done = stop_after(bonus)
        else:
            # 거절: 초안 접두를 확정하고, 두 캐시를 L+i까지 되긴 뒤
            # replacement를 양쪽 캐시에 붙인다.
            keep = target_cache.seq_len - gamma + len(accepted_tokens)
            target_cache.truncate(keep)
            draft_cache.truncate(keep)
            for token in accepted_tokens:
                if stop_after(token):
                    done = True
                    break
            if not done:
                pending_p, pending_q = _append_both(
                    target_model, target_cache, draft_model, draft_cache,
                    replacement, temperature, device)
                done = stop_after(replacement)
        if done:
            break

    _sync_if_cuda(device)
    wall_ns = time.perf_counter_ns() - start
    return SpecResult(new_ids=new_ids, rounds=rounds, proposed=proposed,
                      accepted=accepted, wall_ns=wall_ns)


def _append_both(target_model, target_cache, draft_model, draft_cache,
                 token: int, temperature: float, device):
    """확정 토큰 하나를 양쪽 캐시에 붙이고 새 대기 분포 (p, q)를 돌려준다."""
    with torch.no_grad():
        p_logits = target_model(torch.tensor([[token]], device=device),
                                cache=target_cache, start_pos=target_cache.seq_len)
        d_logits = draft_model(torch.tensor([[token]], device=device),
                               cache=draft_cache, start_pos=draft_cache.seq_len)
    return (draft_probabilities(p_logits[0, -1], temperature),
            draft_probabilities(d_logits[0, -1], temperature))