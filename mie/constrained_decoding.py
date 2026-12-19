"""ch14 제약 디코딩: 정규식 → NFA → on-the-fly 부분 집합 전이.

정규식 구문(이 lab의 부분집합): 리터럴, 문자 클래스([0-9], [a-z], 부정 [^...]),
'|', 연결, '*', '+', '?', '()', '.', \\d \\w \\s와 부정 \\D \\W \\S.
지원하지 않는 구문(^, $, {m,n}, (?...), 역참조, \\b, 중첩 반복(a**, a+*, a*+, a??, a?+ 등),
빈 패턴, 빈·닫히지 않은 클래스, 클래스 끝 '-')는 FSMError로 끝낸다(조용히/pass하지 않는다).

vocab 인자(allowed_tokens·build_vocab_index의 문자열 목록)는 raw 어휘 문자열이 아니라
각 토큰이 실제로 디코드되는 글자여야 한다(Tokenizer.decoded_token_texts). 바이트 수준
BPE의 raw 문자열("Ġt", "Ċ")은 최종 출력의 디코드 글자(" t", "\\n")와 다르므로, raw를
FSM에 넣으면 제약이 출력과 어긋난다(리뷰 F153-r1 HIGH).

문서화된 편차 두 가지(Python re와 다름):
- '.'은 줄바꿈 '\\n'을 제외한 아무 글자나 받는다(Python re의 기본과 같다).
- 부정 클래스와 \\D \\W \\S는 ASCII 출력 가능 문자(0x20~0x7e) 안에서 여집합을 만든다.
  Python re의 \\D 등이 모든 문자(\\n, \\t, 한글 포함)에서 여집합을 찾는 것과 다르고,
  이 lab의 어휘는 그 범위 밖 글자를 토큰에 넣지 않는다는 전제다.

상태는 NFA 상태 id의 frozenset이다. epsilon 폐쇄를 마친 상태 집합만 상태이고,
한 글자를 옮길 때 죽으면(None) 더 이상 진행하지 않는다. 허용 토큰은 글자 단위로
옮길 수 있고 끝 상태가 수락에 도달 가능해야 한다(is_completable: 모든 전이를
any-char로 봐도 수락에 닿을 수 있는 over-approximation. 클래스는 컴파일 때
비어 있지 않음을 보장하므로 전이는 실제 문자로 밟을 수 있다).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

__all__ = [
    "FSMError",
    "FSM",
    "VocabIndex",
    "compile_fsm",
    "step_fsm",
    "is_accept",
    "is_completable",
    "allowed_tokens",
    "build_vocab_index",
    "apply_mask",
]

PRINTABLE = frozenset(chr(c) for c in range(0x20, 0x7F))
_DIGITS = frozenset("0123456789")
_WORD = _DIGITS | frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_"
)
_SPACE = frozenset(" \t\n\r\v\f")


class FSMError(ValueError):
    """정규식을 이 lab의 FSM 부분집합으로 옮길 수 없을 때."""


def _shorthand(kind: str) -> frozenset:
    if kind == "d":
        return _DIGITS
    if kind == "w":
        return _WORD
    if kind == "s":
        return _SPACE
    if kind == "D":
        return PRINTABLE - _DIGITS
    if kind == "W":
        return PRINTABLE - _WORD
    if kind == "S":
        return PRINTABLE - _SPACE
    raise FSMError(f"모르는 짧은 클래스 \\{kind}")


# ── 정규식 파서(AST) ───────────────────────────────────────────────────────
# 노드: ("lit", ch) / ("class", frozenset) / ("dot",)
#       ("cat", [노드…]) / ("alt", [노드…]) / ("star"|"plus"|"quest", 노드)

_LITERAL_ESCAPES = {"\\": "\\", "]": "]", "-": "-", "^": "^", ".": ".",
                    "+": "+", "*": "*", "?": "?", "(": "(", ")": ")", "|": "|"}
_ESCAPED_CHARS = {"n": "\n", "t": "\t", "r": "\r"}


class _Parser:
    def __init__(self, pattern: str):
        self.pattern = pattern
        self.i = 0

    def _eof(self) -> bool:
        return self.i >= len(self.pattern)

    def parse(self):
        if not self.pattern:
            raise FSMError("정규식이 비어 있다")
        node = self._parse_alt()
        if not self._eof():
            raise FSMError(f"닫지 않은 기호가 남아 있다: {self.pattern[self.i]!r}")
        return node

    def _parse_alt(self):
        branches = [self._parse_cat()]
        while not self._eof() and self.pattern[self.i] == "|":
            self.i += 1
            branches.append(self._parse_cat())
        return branches[0] if len(branches) == 1 else ("alt", branches)

    def _parse_cat(self):
        items = []
        while not self._eof() and self.pattern[self.i] not in ("|", ")"):
            items.append(self._parse_piece())
        if not items:
            raise FSMError("빈 부분 정규식(연결항이 비어 있다)")
        return items[0] if len(items) == 1 else ("cat", items)

    def _parse_piece(self):
        node = self._parse_atom()
        repeated = False
        while not self._eof() and self.pattern[self.i] in ("*", "+", "?"):
            if repeated:
                # 중첩 반복(a**, a+*, a*+, a??, a?+ 등)은 문서화된 부분집합에 없다:
                # Python re도 multiple repeat로 거부하고, *+·??·?+는 possessive·lazy
                # 의미가 있어 같은 구문으로 받아들여선 안 된다(리뷰 F153-r1 MEDIUM-2).
                raise FSMError(
                    f"중첩 반복({self.pattern[self.i]!r})은 지원하지 않는다")
            kind = {"*": "star", "+": "plus", "?": "quest"}[self.pattern[self.i]]
            self.i += 1
            node = (kind, node)
            repeated = True
        return node

    def _parse_atom(self):
        c = self.pattern[self.i]
        if c == "(":
            self.i += 1
            if not self._eof() and self.pattern[self.i] == "?":
                raise FSMError("(?...) 구문(그룹 플래그·루크어헤드)은 지원하지 않는다")
            node = self._parse_alt()
            if self._eof() or self.pattern[self.i] != ")":
                raise FSMError("닫는 ')'이 없다")
            self.i += 1
            return node
        if c == ".":
            self.i += 1
            return ("dot",)
        if c == "[":
            return self._parse_class()
        if c == "\\":
            return self._parse_escape()
        if c in ("^", "$"):
            raise FSMError(f"{c!r}는 지원하지 않는다(줄 시작·끝 앵커)")
        if c == "{":
            raise FSMError("{m,n} 반복은 지원하지 않는다")
        if c in ("*", "+", "?"):
            raise FSMError(f"반복 기호 {c!r} 앞에 항이 없다")
        self.i += 1
        return ("lit", c)

    def _parse_escape(self):
        self.i += 1  # 역슬래시
        if self._eof():
            raise FSMError("'\\' 뒤에 글자가 없다")
        c = self.pattern[self.i]
        self.i += 1
        if c in ("d", "w", "s", "D", "W", "S"):
            return ("class", _shorthand(c))
        if c in _ESCAPED_CHARS:
            return ("lit", _ESCAPED_CHARS[c])
        if c in _LITERAL_ESCAPES:
            return ("lit", _LITERAL_ESCAPES[c])
        if c == "b":
            raise FSMError("\\b(단어 경계)는 지원하지 않는다")
        if c.isdigit():
            raise FSMError("역참조는 지원하지 않는다")
        raise FSMError(f"모르는 이스케이프 \\{c}")

    def _parse_class(self):
        self.i += 1  # '['
        negate = False
        if not self._eof() and self.pattern[self.i] == "^":
            negate = True
            self.i += 1
        chars: set[str] = set()
        first = True
        while True:
            if self._eof():
                raise FSMError("닫는 ']'이 없다")
            if self.pattern[self.i] == "]" and not first:
                self.i += 1
                break
            first = False
            item = self._class_item()
            # 클래스 끝의 '-'(닫는 ']' 바로 앞)는 모호해서 거부한다(이 lab의 부분집합).
            if (not self._eof() and self.pattern[self.i] == "-"
                    and self.i + 1 < len(self.pattern) and self.pattern[self.i + 1] == "]"):
                raise FSMError("문자 클래스 끝의 '-'는 지원하지 않는다")
            # 범위(a-z): 한 글자 아이템 뒤의 '-'이고 그 뒤가 ']'가 아니면 범위로 본다.
            if (len(item) == 1 and not self._eof() and self.pattern[self.i] == "-"
                    and self.i + 1 < len(self.pattern) and self.pattern[self.i + 1] != "]"):
                hi = self.pattern[self.i + 1]
                self.i += 2
                lo = next(iter(item))
                if ord(hi) < ord(lo):
                    raise FSMError(f"거꾸로인 문자 범위 {lo}-{hi}")
                chars.update(chr(k) for k in range(ord(lo), ord(hi) + 1))
            else:
                chars.update(item)
        if not chars:
            raise FSMError("빈 문자 클래스")
        if negate:
            chars = set(PRINTABLE) - chars
        if not chars:
            raise FSMError("부정 문자 클래스가 비어 있다(출력 가능 문자 전부가 제외된다)")
        return ("class", frozenset(chars))

    def _class_item(self) -> frozenset:
        c = self.pattern[self.i]
        self.i += 1
        if c != "\\":
            return frozenset([c])
        if self._eof():
            raise FSMError("'\\' 뒤에 글자가 없다")
        e = self.pattern[self.i]
        self.i += 1
        if e in ("d", "w", "s", "D", "W", "S"):
            return _shorthand(e)
        if e in _ESCAPED_CHARS:
            return frozenset([_ESCAPED_CHARS[e]])
        if e in _LITERAL_ESCAPES:
            return frozenset([_LITERAL_ESCAPES[e]])
        raise FSMError(f"모르는 클래스 이스케이프 \\{e}")


# ── NFA(Thompson 구성) ────────────────────────────────────────────────────
# pred: None(epsilon) / ("char", ch) / ("class", frozenset) / ("dot",)


@dataclass(frozen=True)
class FSM:
    pattern: str
    n_states: int
    start: frozenset        # NFA 시작 상태의 epsilon 폐쇄
    accept: frozenset       # NFA 수락 상태 id 모음
    succ: dict = field(compare=False)   # src -> ((pred, dst), …)


class _Builder:
    def __init__(self):
        self.edges: list[tuple[int, object, int]] = []
        self.n = 0

    def _new(self) -> int:
        s = self.n
        self.n += 1
        return s

    def _add(self, src: int, pred, dst: int) -> None:
        self.edges.append((src, pred, dst))

    def build(self, node):
        kind = node[0]
        if kind in ("lit", "class"):
            s, t = self._new(), self._new()
            pred = ("char", node[1]) if kind == "lit" else node
            self._add(s, pred, t)
            return s, t
        if kind == "dot":
            s, t = self._new(), self._new()
            self._add(s, ("dot",), t)
            return s, t
        if kind == "cat":
            start, end = self.build(node[1][0])
            for sub in node[1][1:]:
                s, t = self.build(sub)
                self._add(end, None, s)
                end = t
            return start, end
        if kind == "alt":
            s, t = self._new(), self._new()
            for sub in node[1]:
                bs, be = self.build(sub)
                self._add(s, None, bs)
                self._add(be, None, t)
            return s, t
        if kind == "star":
            s, t = self._new(), self._new()
            self._add(s, None, t)          # 건너뛰기
            bs, be = self.build(node[1])
            self._add(s, None, bs)
            self._add(be, None, t)
            self._add(be, None, bs)        # 반복
            return s, t
        if kind == "plus":
            # star에서 건너뛰기 간선만 뺀 형태: 본체 하나, 진입·반복·종료.
            # 본체를 두 번 복사하면 구조상 대칭인 끝 상태가 다른 집합으로 갈려
            # 부분 집합 DFA가 불필요하게 상태 수를 늘린다(시작 상태 + 반복 상태 둘).
            s, t = self._new(), self._new()
            bs, be = self.build(node[1])
            self._add(s, None, bs)           # 진입: 한 번은 밟아야 한다
            self._add(be, None, bs)          # 반복: 본체 끝에서 본체 시작으로
            self._add(be, None, t)           # 종료
            return s, t
        if kind == "quest":
            s, t = self._new(), self._new()
            self._add(s, None, t)          # 건너뛰기
            bs, be = self.build(node[1])
            self._add(s, None, bs)
            self._add(be, None, t)
            return s, t
        raise FSMError(f"모르는 AST 노드: {kind!r}")


def compile_fsm(pattern: str) -> FSM:
    """정규식을 FSM으로 컴파일한다. 지원하지 않는 구문은 FSMError."""
    ast = _Parser(pattern).parse()
    builder = _Builder()
    start, end = builder.build(ast)
    succ: dict[int, list[tuple[object, int]]] = {}
    for src, pred, dst in builder.edges:
        succ.setdefault(src, []).append((pred, dst))
    succ = {k: tuple(v) for k, v in succ.items()}
    return FSM(
        pattern=pattern,
        n_states=builder.n,
        start=frozenset(_closure(succ, {start})),
        accept=frozenset([end]),
        succ=succ,
    )


def _closure(succ: dict, start_set) -> set:
    seen = set(start_set)
    stack = list(start_set)
    while stack:
        s = stack.pop()
        for pred, dst in succ.get(s, ()):
            if pred is None and dst not in seen:
                seen.add(dst)
                stack.append(dst)
    return seen


def _matches(pred, ch: str) -> bool:
    if pred[0] == "char":
        return ch == pred[1]
    if pred[0] == "class":
        return ch in pred[1]
    if pred[0] == "dot":
        return ch != "\n"
    raise FSMError(f"epsilon 전이는 글자 전이에 쓰지 않는다: {pred!r}")


def step_fsm(fsm: FSM, states: frozenset | None, ch: str) -> frozenset | None:
    """상태 집합에서 글자 한 개를 옮긴 뒤의 상태를 돌려준다. 죽으면 None.

    states가 None(이미 죽은 상태)이면 None을 돌려준다.
    """
    if states is None:
        return None
    moved: set[int] = set()
    for src in states:
        for pred, dst in fsm.succ.get(src, ()):
            if pred is None:
                continue  # epsilon 전이는 글자 전이가 아니라 폐쇄(_closure)가 따라간다
            if _matches(pred, ch):
                moved.add(dst)
    if not moved:
        return None
    return frozenset(_closure(fsm.succ, moved))


def is_accept(fsm: FSM, states: frozenset | None) -> bool:
    """상태 집합이 수락 상태에 닿아 있으면 True. 죽은 상태(None)는 False."""
    if states is None:
        return False
    return not states.isdisjoint(fsm.accept)


def is_completable(fsm: FSM, states: frozenset | None) -> bool:
    """states에서 아무 글자열이나 옮겨 수락에 도달할 수 있으면 True.

    모든 전이를 조건 없이 밟는다(클래스는 비어 있지 않음이 컴파일 때 보장된다).
    """
    if states is None:
        return False
    seen: set[int] = set()
    stack: list[int] = []

    def push(start_set) -> None:
        for s in _closure(fsm.succ, start_set):
            if s not in seen:
                seen.add(s)
                stack.append(s)

    push(states)
    while stack:
        s = stack.pop()
        if s in fsm.accept:
            return True
        for _pred, dst in fsm.succ.get(s, ()):
            if dst not in seen:
                push({dst})
    return False


def allowed_tokens(fsm: FSM, states: frozenset | None, vocab: list[str]) -> list[int]:
    """states에서 글자 단위로 옮길 수 있고 끝이 수락에 도달 가능한 토큰의 index 목록."""
    out: list[int] = []
    for i, token in enumerate(vocab):
        cur = states
        ok = True
        for ch in token:
            cur = step_fsm(fsm, cur, ch)
            if cur is None:
                ok = False
                break
        if ok and is_completable(fsm, cur):
            out.append(i)
    return out


@dataclass(frozen=True)
class VocabIndex:
    """상태별 허용 토큰 색인. states[0]은 fsm.start이고 BFS 순서로 결정론적이다."""

    states: list
    allowed: list          # allowed[k]는 states[k]의 허용 토큰 index 목록
    index: dict            # 상태 → 허용 토큰 index 목록(allowed와 같은 객체)


def build_vocab_index(fsm: FSM, vocab: list[str]) -> VocabIndex:
    """시작 상태에서 허용 토큰을 타고 도달 가능한 상태들의 색인을 만든다.

    구축은 샘플링 경로 밖에서 한 번 하고, 런타임은 index[state] 조회만 한다.
    """
    states: list = []
    allowed: list = []
    index: dict = {}
    queue = [fsm.start]
    seen = {fsm.start}
    while queue:
        s = queue.pop(0)
        al = allowed_tokens(fsm, s, vocab)
        states.append(s)
        allowed.append(al)
        index[s] = al
        for i in al:
            cur = s
            for ch in vocab[i]:
                cur = step_fsm(fsm, cur, ch)
            if cur not in seen:
                seen.add(cur)
                queue.append(cur)
    return VocabIndex(states=states, allowed=allowed, index=index)


def apply_mask(logits: torch.Tensor, allowed: list[int]) -> torch.Tensor:
    """허용 집합 밖의 로짓을 -inf로 만든 새 텐서를 돌려준다(입력은 바꾸지 않는다).

    softmax하면 허용 집합 위에서 재정규화된다: t∈A이면 p'(t)=p(t)/Σ_{u∈A}p(u).
    허용 집합이 비어 있거나 index가 어휘 범위를 벗어나면 ValueError.
    """
    n = logits.shape[-1]
    if not allowed:
        raise ValueError("허용 토큰 집합이 비어 있다(마스크를 적용할 수 없다)")
    for i in allowed:
        if not (0 <= i < n):
            raise ValueError(f"허용 토큰 index {i}가 어휘 범위[0, {n})를 벗어났다")
    keep = torch.zeros(n, dtype=torch.bool, device=logits.device)
    keep[torch.as_tensor(list(allowed), device=logits.device)] = True
    return logits.masked_fill(~keep, float("-inf"))