"""tokenizer.json 래퍼.

encode는 BOS를 앞에 붙이지 않는다(SmolLM2 tokenizer.json 그대로이며
HF tok(text)["input_ids"]와 같다). 그래서 프롬프트 길이 P는 본문 토큰 수다.
bos_id·eos_id는 tokenizer_config.json의 bos_token·eos_token을 어휘에서 찾는 값이고,
없으면 None이다.
"""

import json
from pathlib import Path

from tokenizers import Tokenizer as _Tokenizer

__all__ = ["Tokenizer"]


class Tokenizer:
    def __init__(self, tokenizer: _Tokenizer, bos_id: int | None, eos_id: int | None):
        self._tok = tokenizer
        self.bos_id = bos_id
        self.eos_id = eos_id
        self._inverse_vocab = {i: s for s, i in tokenizer.get_vocab().items()}

    @classmethod
    def from_pretrained(cls, path: Path) -> "Tokenizer":
        path = Path(path)
        tokenizer = _Tokenizer.from_file(str(path / "tokenizer.json"))
        bos_id = None
        eos_id = None
        config_path = path / "tokenizer_config.json"
        if config_path.is_file():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            for key in ("bos_token", "eos_token"):
                token = config.get(key)
                if isinstance(token, str):
                    token_id = tokenizer.token_to_id(token)
                    if key == "bos_token":
                        bos_id = token_id
                    else:
                        eos_id = token_id
        return cls(tokenizer, bos_id, eos_id)

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        return self._tok.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids: list[int]) -> str:
        return self._tok.decode(ids)

    def new_decode_stream(self):
        """special token을 건너뛰는 증분 디코더를 만든다."""
        from tokenizers.decoders import DecodeStream

        return DecodeStream(skip_special_tokens=True)

    def step_decode_stream(self, stream, token_id: int):
        return stream.step(self._tok, token_id)

    def decoded_token_texts(self) -> dict[int, str]:
        """token id → decode([id])가 내는 글자. ch14 제약 디코딩 FSM 입력에 쓴다.

        get_vocab()의 raw 문자열은 바이트 수준 BPE 기호("Ġt", "Ċ", "<|endoftext|>" 등)이고
        모델의 실제 출력이 디코드되는 글자(" t", "\n", "")와 다르다. FSM을 raw 문자열로
        돌리면 제약이 최종 출력과 어긋난다. <|endoftext|> 같은 special
        token은 ""로 디코드되고, 빈 글자 토큰은 FSM이 빈 문자열을 받아들이는 자리에서만 허용된다
        (allowed_tokens의 is_completable 판정).
        토큰별 decode라는 점에 유의한다: 멀티바이트 UTF-8 글자가 두 토큰에 걸쳐 갈라지면
        각 조각이 U+FFFD가 되어 전체 시퀀스 한 번에 디코드한 것과 다를 수 있다. ASCII
        패턴은 이 차이의 영향을 받지 않고, 전체 디코드 기준 검증은 생성 끝에서 따로 한다.
        """
        return {i: self._tok.decode([i]) for i in self._inverse_vocab}

    def token_strings(self, ids: list[int]) -> list[str]:
        """id별 토큰 문자열. mie generate --show-ids 출력에 쓴다."""
        return [self._inverse_vocab[i] for i in ids]