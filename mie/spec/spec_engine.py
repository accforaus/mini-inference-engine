"""초안·검증 루프와 대상 KV 캐시 되감기(ch11, Leviathan et al. 2022).

라운드 구조:
1. 초안: 초안 모델이 자체 KV 캐시로 γ개를 제안하고 위치별 분포 q_i를 기록한다.
2. 검증: 대상 모델이 [마지막 확정 토큰, 추측 γ개]의 γ+1토큰을 한 번의
   순전파로 검증한다. 출력 j는 추측 j를 심사하는 대상 분포 p_j이고, 마지막
   출력은 모든 추측을 수용한 뒤 뽑는 bonus의 분포 p_γ다.
3. 수용-거절: d_i를 min(1, p_i[d_i]/q_i[d_i])로 수용한다. 위치 i에서 거절하면
   두 캐시를 수용한 접두 길이까지 되긴 뒤 replacement를
   norm(max(0, p_i-q_i))에서 뽑는다. 전부 수용하면 마지막 대상 분포에서
   bonus를 뽑는다.

prefill은 프롬프트를 두 모델에 넣고 첫 토큰을 대상 분포에서 뽑는다. 이 첫
토큰은 라운드에 세지 않고 prefill 시간에 포함한다. 라운드 시작 시 대상 캐시에는
마지막 확정 토큰을 뺀 모든 토큰이 있고, 그 토큰은 다음 대상 입력의 맨 앞에
붙는다. 뽑은 토큰은 바로 두 캐시에 넣지 않는다. 전부 수용한 뒤 초안 캐시에는
마지막 추측이 빠져 있으므로 다음 라운드의 첫 초안 입력은 두 토큰이다.

온도는 두 모델에 같은 값을 적용한다. temperature 0이면 p·q가 점 질량이
되어 greedy 특수 사례(초안 == 대상 argmax면 수용)가 같은 코드 경로로
돌아간다.
"""

import time
from dataclasses import dataclass, field
from fractions import Fraction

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
    rounds: int                 # 대상 decode 순전파 수(라운드 수)
    proposed: int               # 제안된 초안 토큰 수
    accepted: int               # 수용된 초안 토큰 수(bonus·replacement는 포함하지 않는다)
    wall_ns: int                # 전체 생성 시간
    prefill_ns: int = 0         # 프롬프트 prefill 시간
    decode_ns: int = 0          # decode 전용 시간
    reviewed_by_position: list[int] = field(default_factory=list)
    accepted_by_position: list[int] = field(default_factory=list)
    complete_reviewed_by_position: list[int] = field(default_factory=list)
    complete_accepted_by_position: list[int] = field(default_factory=list)
    complete_rounds: int = 0
    complete_tokens: int = 0
    truncated_rounds: int = 0
    eos_rounds: int = 0

    @property
    def acceptance(self) -> float:
        """수용률 α = 수용 토큰 / 제안 토큰."""
        return self.accepted / self.proposed if self.proposed else 0.0

    @property
    def reviewed_total(self) -> int:
        return sum(self.reviewed_by_position)

    @property
    def p_hat(self) -> float:
        """전체 심사 중 수용의 비율. 기존 acceptance와 분모가 다르다."""
        reviewed = self.reviewed_total
        return float(Fraction(self.accepted, reviewed)) if reviewed else 0.0

    @property
    def complete_p_hat(self) -> float | None:
        """라운드 시작 잔여 길이가 gamma + 1 이상인 완결 라운드의 수용률.

        EOS로 끝난 라운드와 시작 시 잔여 길이가 부족한 잘림 라운드는 제외한다.
        EOS를 켠 실행에서는 이 분류가 생성 결과에 영향받으므로 예측 비교가
        치우칠 수 있다.
        """
        reviewed = sum(self.complete_reviewed_by_position)
        if not reviewed:
            return None
        accepted = sum(self.complete_accepted_by_position)
        return float(Fraction(accepted, reviewed))

    @property
    def position_acceptance(self) -> list[float | None]:
        """위치별 조건부 수용률 p_j. 심사가 없으면 정의할 수 없다."""
        return [
            float(Fraction(accepted, reviewed)) if reviewed else None
            for reviewed, accepted in zip(
                self.reviewed_by_position, self.accepted_by_position,
            )
        ]

    @property
    def complete_position_acceptance(self) -> list[float | None]:
        return [
            float(Fraction(accepted, reviewed)) if reviewed else None
            for reviewed, accepted in zip(
                self.complete_reviewed_by_position,
                self.complete_accepted_by_position,
            )
        ]

    @property
    def complete_tokens_per_verify(self) -> float | None:
        if not self.complete_rounds:
            return None
        return float(Fraction(self.complete_tokens, self.complete_rounds))

    @property
    def tokens_per_verify(self) -> float:
        """prefill 첫 토큰을 제외한 검증 한 번당 생성 토큰 수의 실측치."""
        decode_tokens = max(len(self.new_ids) - 1, 0)
        return decode_tokens / self.rounds if self.rounds else 0.0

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
    완결·잘림은 라운드 시작 시점의 남은 길이가 gamma + 1 이상인지로 정한다.
    남은 길이에 맞춰 추측 수를 min(gamma, 남은 길이 - 1)로 줄이고, 0이면
    대상 모델만 한 번 실행한다. EOS로 끝난 라운드는 eos_rounds로 따로 세고
    완결 표본에서 뺀다.
    """
    if gamma < 1:
        raise ValueError(f"gamma는 1 이상이어야 하다: {gamma}")
    if temperature < 0:
        raise ValueError(f"온도는 0 이상이어야 하다: {temperature}")
    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens는 1 이상이어야 하다: {max_new_tokens}")
    rng = Mulberry32(seed)

    _sync_if_cuda(device)
    prefill_start = time.perf_counter_ns()
    ids = torch.tensor([list(prompt_ids)], device=device)
    with torch.no_grad():
        # prefill: 프롬프트를 두 캐시에 넣고 첫 토큰은 대상 분포에서 뽑는다.
        t_logits = target_model(ids, cache=target_cache, start_pos=0)
        draft_model(ids, cache=draft_cache, start_pos=0)
        first_p = draft_probabilities(t_logits[0, -1], temperature)

    first = sample_index(first_p, rng.next_float())
    _sync_if_cuda(device)
    decode_start = time.perf_counter_ns()
    prefill_ns = decode_start - prefill_start

    new_ids: list[int] = [first]
    rounds = 0
    proposed = 0
    accepted = 0
    reviewed_by_position = [0] * gamma
    accepted_by_position = [0] * gamma
    complete_reviewed_by_position = [0] * gamma
    complete_accepted_by_position = [0] * gamma
    complete_rounds = 0
    complete_tokens = 0
    truncated_rounds = 0
    eos_rounds = 0
    # 전부 수용한 라운드 후 초안 캐시에 없는 마지막 제안 토큰을 다음
    # 라운드 첫 입력 맨 앞에 붙이기 위해 하나만 저장한다.
    draft_carry: list[int] = []

    while len(new_ids) < max_new_tokens:
        if eos_id is not None and new_ids[-1] == eos_id:
            break
        round_start = len(new_ids)
        remaining_at_start = max_new_tokens - round_start
        draft_count = min(gamma, remaining_at_start - 1)
        rounds += 1
        target_start = target_cache.seq_len
        pending = new_ids[-1]
        reviewed_count = 0
        accepted_count = 0
        done = False

        if draft_count == 0:
            # 남은 토큰이 하나이므로 추측 없이 대상만 한 번 실행한다.
            with torch.no_grad():
                logits = target_model(
                    torch.tensor([[pending]], device=device),
                    cache=target_cache, start_pos=target_cache.seq_len,
                )
            p = draft_probabilities(logits[0, -1], temperature)
            new_ids.append(sample_index(p, rng.next_float()))
            done = True
        else:
            proposal = propose_draft(
                draft_model, draft_cache, gamma=draft_count,
                initial_tokens=draft_carry + [pending], temperature=temperature,
                rng=rng, device=device,
            )
            proposed += draft_count
            # 대상은 pending과 모든 추측을 한 번에 넣는다. 출력 k+1개 중
            # 처음 k개는 수용-거절에, 마지막 하나는 bonus 분포다.
            target_ids = [pending] + proposal.tokens
            with torch.no_grad():
                v_logits = target_model(
                    torch.tensor([target_ids], device=device),
                    cache=target_cache, start_pos=target_cache.seq_len,
                )
            p_rows = [
                draft_probabilities(v_logits[0, j], temperature)
                for j in range(draft_count + 1)
            ]
            accepted_tokens, replacement = accept_reject(
                p_rows[:draft_count], proposal.q_rows, proposal.tokens, rng)
            accepted += len(accepted_tokens)
            accepted_count = len(accepted_tokens)
            # accept_reject는 첫 거절 전까지 각 위치를 심사한다. 뒤 위치는
            # 심사 대상이 아니며, bonus·replacement는 수용 카운트에 넣지 않는다.
            reviewed_count = (
                draft_count if replacement is None else accepted_count + 1
            )
            for position in range(reviewed_count):
                reviewed_by_position[position] += 1
            for position in range(accepted_count):
                accepted_by_position[position] += 1

            if replacement is None:
                # 전부 수용: 먼저 제안 중 EOS가 있는지 확인한다.
                eos_position = next(
                    (i for i, token in enumerate(proposal.tokens)
                     if eos_id is not None and token == eos_id),
                    None,
                )
                if eos_position is not None:
                    new_ids.extend(proposal.tokens[:eos_position + 1])
                    # EOS와 그 뒤의 추측은 캐시에 남기지 않는다.
                    keep = target_start + 1 + eos_position
                    target_cache.truncate(keep)
                    draft_cache.truncate(keep)
                    done = True
                else:
                    bonus = sample_index(p_rows[draft_count], rng.next_float())
                    new_ids.extend(proposal.tokens)
                    new_ids.append(bonus)
                    if eos_id is not None and bonus == eos_id:
                        done = True
                    else:
                        # bonus는 아직 캐시에 없다. 대상 캐시는 이미 pending과
                        # 모든 추측을 갖고 있고, 초안 캐시는 마지막 추측이 빠져 있다.
                        draft_carry = [proposal.tokens[-1]]
            else:
                # 거절: 수용된 접두와 replacement만 생성에 사용한다.
                candidates = accepted_tokens + [replacement]
                eos_position = next(
                    (i for i, token in enumerate(candidates)
                     if eos_id is not None and token == eos_id),
                    None,
                )
                if eos_position is not None:
                    new_ids.extend(candidates[:eos_position + 1])
                    if eos_position < accepted_count:
                        keep = target_start + 1 + eos_position
                    else:
                        # replacement가 EOS인 경우 replacement는 넣지 않는다.
                        keep = target_start + 1 + accepted_count
                    target_cache.truncate(keep)
                    draft_cache.truncate(keep)
                    done = True
                else:
                    new_ids.extend(candidates)
                    # replacement는 다음 라운드 입력으로 남기고 두 캐시를
                    # prompt + pending + 수용된 접두 길이로 되긴다.
                    keep = target_start + 1 + accepted_count
                    target_cache.truncate(keep)
                    draft_cache.truncate(keep)
                    draft_carry = []

        round_emitted = len(new_ids) - round_start
        if eos_id is not None and new_ids[-1] == eos_id:
            eos_rounds += 1
        elif remaining_at_start >= gamma + 1:
            complete_rounds += 1
            complete_tokens += round_emitted
            for position in range(reviewed_count):
                complete_reviewed_by_position[position] += 1
            for position in range(accepted_count):
                complete_accepted_by_position[position] += 1
        else:
            truncated_rounds += 1
        if done or len(new_ids) >= max_new_tokens:
            break

    _sync_if_cuda(device)
    wall_end = time.perf_counter_ns()
    decode_ns = wall_end - decode_start
    wall_ns = prefill_ns + decode_ns
    return SpecResult(
        new_ids=new_ids, rounds=rounds, proposed=proposed,
        accepted=accepted, wall_ns=wall_ns,
        prefill_ns=prefill_ns, decode_ns=decode_ns,
        reviewed_by_position=reviewed_by_position,
        accepted_by_position=accepted_by_position,
        complete_reviewed_by_position=complete_reviewed_by_position,
        complete_accepted_by_position=complete_accepted_by_position,
        complete_rounds=complete_rounds, complete_tokens=complete_tokens,
        truncated_rounds=truncated_rounds, eos_rounds=eos_rounds,
    )
