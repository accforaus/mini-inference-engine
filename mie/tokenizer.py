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

    def token_strings(self, ids: list[int]) -> list[str]:
        """id별 토큰 문자열. mie generate --show-ids 출력에 쓴다."""
        return [self._inverse_vocab[i] for i in ids]