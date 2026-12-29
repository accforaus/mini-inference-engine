"""ch14 제약 디코딩: 정규식 → NFA → on-the-fly 부분 집합 전이.

정규식 구문(이 lab의 부분집합): 리터럴, 문자 클래스([0-9], [a-z], 부정 [^...],
범위 경계에 \\uXXXX·\\UXXXXXXXX 이스케이프 포함), '|', 연결, '*', '+', '?', '()',
'.', \\d \\w \\s와 부정 \\D \\W \\S, 글자 이스케이프 \\uXXXX·\\UXXXXXXXX.
지원하지 않는 구문(^, $, {m,n}, (?...), 역참조, \\b, 중첩 반복(a**, a+*, a*+, a??, a?+ 등),
빈 패턴, 빈·닫히지 않은 클래스, 클래스 끝 '-')는 FSMError로 끝낸다(조용히/pass하지 않는다).

vocab 인자(allowed_tokens·build_vocab_index의 문자열 목록)는 raw 어휘 문자열이 아니라
각 토큰이 실제로 디코드되는 글자여야 한다(Tokenizer.decoded_token_texts). 바이트 수준
BPE의 raw 문자열("Ġt", "Ċ")은 최종 출력의 디코드 글자(" t", "\\n")와 다르므로, raw를
FSM에 넣으면 제약이 최종 출력과 어긋난다.

문서화된 편차 두 가지(Python re와 다름):
- '.'은 줄바꿈 '\\n'을 제외한 아무 글자나 받는다(Python re의 기본과 같다).
- 부정 클래스와 \\D \\W \\S는 ASCII 출력 가능 문자(0x20~0x7e) 안에서 여집합을 만든다.
  Python re의 \\D 등이 모든 문자(\\n, \\t, 한글 포함)에서 여집합을 찾는 것과 다르고,
  이 lab의 어휘는 그 범위 밖 글자를 토큰에 넣지 않는다는 전제다.

F199(결정 4) 확장: \\uXXXX·\\UXXXXXXXX 리터럴 이스케이프와 문자 클래스의 범위
predicate가 추가됐다. 클래스 범위는 글자 집합으로 펼치지 않고 범위 predicate로
들기 때문에 큰 유니코드 범위도 메모리 폭발이 없다. 예외는 부정 클래스의 범위뿐:
여집합을 글자 집합으로 계산해야 하므로 글자로 펼치고, 폭이
_NEGATED_RANGE_MAX_SPAN(256)을 넘는 부정 클래스는 FSMError로 거부한다.

F199 후속(상한 지표): _count_reachable_dfa_states가 어휘 없이 결정화 후
도달 가능한 DFA 상태 수를 새는다(mie.schema의 MAX_DFA_STATES 상한이 씀).
NFA 상태 수는 이 상한의 지표가 아니다.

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
# 부정 클래스는 PRINTABLE 여집합을 글자 집합으로 계산하므로 범위를 글자로 펼친다:
# 집합 폭발을 막려고 폭에 제한을 둔다.
_NEGATED_RANGE_MAX_SPAN = 256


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
# 노드: ("lit", ch) / ("class", frozenset, ranges) / ("dot",)
#       ("cat", [노드…]) / ("alt", [노드…]) / ("star"|"plus"|"quest", 노드)
#   ranges는 (lo, hi) 한 글자 범위 쌍의 튜플이다: 범위는 글자 집합으로 펼치지
#   않는다(부정 클래스의 범위만 예외로 펼친다).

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
                # 의미가 있어 같은 구문으로 받아들여선 안 된다(fail-closed).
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
            return ("class", _shorthand(c), ())
        if c in _ESCAPED_CHARS:
            return ("lit", _ESCAPED_CHARS[c])
        if c in _LITERAL_ESCAPES:
            return ("lit", _LITERAL_ESCAPES[c])
        if c == "u":
            return ("lit", chr(self._parse_hex(4)))
        if c == "U":
            return ("lit", chr(self._parse_hex(8)))
        if c == "b":
            raise FSMError("\\b(단어 경계)는 지원하지 않는다")
        if c.isdigit():
            raise FSMError("역참조는 지원하지 않는다")
        raise FSMError(f"모르는 이스케이프 \\{c}")

    def _parse_hex(self, n: int) -> int:
        """\\u(4자리)·\\U(8자리) 이스케이프의 16진수를 읽고 글자 번호로 되돌린다."""
        digits = self.pattern[self.i:self.i + n]
        if len(digits) != n or any(d not in "0123456789abcdefABCDEF"
                                   for d in digits):
            raise FSMError(f"유니코드 이스케이프에는 16진수 {n}자리가 필요하다")
        value = int(digits, 16)
        if value > 0x10FFFF:
            raise FSMError(f"유니코드 이스케이프 U+{value:X}가 U+10FFFF를 넘는다")
        self.i += n
        return value

    def _parse_class(self):
        self.i += 1  # '['
        negate = False
        if not self._eof() and self.pattern[self.i] == "^":
            negate = True
            self.i += 1
        chars: set[str] = set()
        ranges: list[tuple[str, str]] = []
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
            # 범위(a-z, [a-\u007A]): 한 글자 아이템 뒤의 '-'이고 그 뒤가 패턴 끝이
            # 아니면 범위로 본다. 경계는 일반 글자나 한 글자 이스케이프를 받는다.
            if (len(item) == 1 and not self._eof() and self.pattern[self.i] == "-"
                    and self.i + 1 < len(self.pattern)):
                self.i += 1  # '-'
                hi = self._class_range_bound()
                lo = next(iter(item))
                if ord(hi) < ord(lo):
                    raise FSMError(f"거꾸로인 문자 범위 {lo!r}-{hi!r}")
                if negate:
                    # 부정 클래스는 PRINTABLE 여집합을 글자 집합으로 계산한다:
                    # 범위를 펼치되 폭이 크면 거부한다(집합 폭발 방지).
                    if ord(hi) - ord(lo) > _NEGATED_RANGE_MAX_SPAN:
                        raise FSMError(
                            f"부정 클래스의 넓은 범위({lo!r}-{hi!r})는 지원하지 않는다")
                    chars.update(chr(k) for k in range(ord(lo), ord(hi) + 1))
                else:
                    ranges.append((lo, hi))
            else:
                chars.update(item)
        if not chars and not ranges:
            raise FSMError("빈 문자 클래스")
        if negate:
            chars = set(PRINTABLE) - chars
            if not chars:
                raise FSMError("부정 문자 클래스가 비어 있다(출력 가능 문자 전부가 제외된다)")
        return ("class", frozenset(chars), tuple(ranges))

    def _class_range_bound(self) -> str:
        """범위의 끝 글자: 일반 글자 한 개나 한 글자를 만드는 이스케이프."""
        c = self.pattern[self.i]
        if c != "\\":
            self.i += 1
            return c
        self.i += 1
        if self._eof():
            raise FSMError("'\\' 뒤에 글자가 없다")
        e = self.pattern[self.i]
        self.i += 1
        if e in ("d", "w", "s", "D", "W", "S"):
            raise FSMError("범위 경계에 짧은 클래스는 쓸 수 없다")
        if e in _ESCAPED_CHARS:
            return _ESCAPED_CHARS[e]
        if e in _LITERAL_ESCAPES:
            return _LITERAL_ESCAPES[e]
        if e == "u":
            return chr(self._parse_hex(4))
        if e == "U":
            return chr(self._parse_hex(8))
        raise FSMError(f"모르는 클래스 이스케이프 \\{e}")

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
        if e == "u":
            return frozenset([chr(self._parse_hex(4))])
        if e == "U":
            return frozenset([chr(self._parse_hex(8))])
        raise FSMError(f"모르는 클래스 이스케이프 \\{e}")


# ── NFA(Thompson 구성) ────────────────────────────────────────────────────
# pred: None(epsilon) / ("char", ch) / ("class", frozenset, ranges) / ("dot",)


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
        if ch in pred[1]:
            return True
        return any(lo <= ch <= hi for lo, hi in pred[2])
    if pred[0] == "dot":
        return ch != "\n"
    raise FSMError(f"epsilon 전이는 글자 전이에 쓰지 않는다: {pred!r}")


def _count_reachable_dfa_states(fsm: FSM, limit: int | None = None) -> int:
    """FSM을 결정화(부분 집합 구성)한 뒤 도달 가능한 DFA 상태 수를 센다.

    알파벳을 "모든 predicate에서 똑같이 동작하는 글자 equivalence class"로
    나눈다: char·class predicate의 글자와 범위 끝점이 잘라내는 지점이고,
    그 사이의 틈은 어떤 predicate 안에서든 소속이 뒤바뀔 수 없다.
    같은 class 안의 글자는 모든 predicate에서 소속이 같으므로 항상 같은
    상태 집합으로 옮기 때문에, 어휘 없이도 전체 알파벳에 대한 상태 수가
    정확하다(더 세세히 쪼개도 같은 수: 전이가 같은 상태 집합으로만 가기
    때문이다). 죽은 상태(빈 집합)도 상태로 하나 센다. limit이 있으면 수치가
    그보다 커지는 순간 계산을 멈추고 FSMError를 낸다.

    mie.schema의 MAX_DFA_STATES 상한이 이 수를 쓴다(도달 DFA 상태 수이지
    NFA 상태 수가 아니다).
    """
    # 서로 다른 predicate를 모으고, class는 ord 비교용 숫자 쌍으로 다듬는다.
    # (pred → 다듬은 항목 매핑은 추가 순서대로 만들어 짝을 보장한다.)
    preds: list = []
    pred_pairs: list = []
    pred_index: dict = {}
    for edges in fsm.succ.values():
        for pred, _dst in edges:
            if pred is not None and pred not in pred_index:
                if pred[0] == "class":
                    item = ("class", pred[1],
                            tuple((ord(a), ord(b)) for a, b in pred[2]))
                else:
                    item = pred
                pred_index[pred] = item
                pred_pairs.append((pred, item))
                preds.append(item)

    def _atom_matches(item, atom) -> bool:
        lo, hi = atom
        kind = item[0]
        if kind == "char":
            return lo <= ord(item[1]) <= hi
        if kind == "class":
            if lo == hi and chr(lo) in item[1]:
                return True
            # 범위 끝점은 잘라내는 지점이라 atom이 범위 안팎으로만 갈린다.
            return any(rlo <= lo and hi <= rhi for rlo, rhi in item[2])
        # dot: '\n'이 잘라내는 지점이므로 어떤 atom도 '\n'을 내부에 못 가진다.
        return not (lo <= 10 <= hi)

    # 잘라내는 지점: char·class 글자, 범위 끝점, dot이 있으면 '\n'.
    cuts: set[str] = set()
    for item in preds:
        if item[0] == "char":
            cuts.add(item[1])
        elif item[0] == "class":
            cuts.update(item[1])
            for a, b in item[2]:
                cuts.add(chr(a))
                cuts.add(chr(b))
        else:
            cuts.add("\n")

    # atom: ord 폐구간(양 끝 포함). 잘라내는 지점 하나씩과 그 사이 틈,
    # 맨 아래·맨 위 틈까지 만든다.
    max_ord = 0x10FFFF
    ords = sorted(ord(c) for c in cuts)
    atoms: list[tuple[int, int]] = []
    if not ords:
        atoms.append((0, max_ord))
    else:
        if ords[0] > 0:
            atoms.append((0, ords[0] - 1))
        prev = None
        for o in ords:
            if prev is not None and o > prev + 1:
                atoms.append((prev + 1, o - 1))
            atoms.append((o, o))
            prev = o
        if prev < max_ord:
            atoms.append((prev + 1, max_ord))

    # predicate 소속 서명이 같은 atom은 전이가 항상 같으므로 하나로 합친다.
    by_sig: dict = {}
    for atom in atoms:
        sig = tuple(_atom_matches(item, atom) for item in preds)
        by_sig.setdefault(sig, atom)
    atoms = list(by_sig.values())

    # 각 atom에 대해 전이를 옮길 수 있는 시작 상태 모음:
    # 확장 때 상태 집합과 교집합으로 좁힌다. predicate별 시작 상태
    # 모음을 먼저 만들어 atom별로 합친다.
    pred_srcs: dict = {}
    for src, edges in fsm.succ.items():
        for pred, _dst in edges:
            if pred is not None:
                pred_srcs.setdefault(pred, set()).add(src)
    active: list[set] = []
    for atom in atoms:
        act: set = set()
        for pred, item in pred_pairs:
            if _atom_matches(item, atom):
                act |= pred_srcs[pred]
        active.append(act)

    # 부분 집합 구성: 상태 수치가 limit을 넘는 순간 멈춘다.
    succ = fsm.succ
    dead = frozenset()
    visited = {fsm.start}
    queue = [fsm.start]
    while queue:
        state = queue.pop()
        for idx, atom in enumerate(atoms):
            cand = state & active[idx]
            if not cand:
                target = dead
            else:
                moved: set = set()
                for src in cand:
                    for pred, dst in succ.get(src, ()):
                        if (pred is not None
                                and _atom_matches(pred_index[pred], atom)):
                            moved.add(dst)
                target = frozenset(_closure(succ, moved)) if moved else dead
            if target not in visited:
                visited.add(target)
                if limit is not None and len(visited) > limit:
                    raise FSMError(
                        f"도달 DFA 상태 수 {len(visited)}가 상한 {limit}을 넘는다")
                queue.append(target)
    return len(visited)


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
    """states에서 완전히 디코드할 수 있고 수락에 도달 가능한 토큰 index.

    빈 토큰과 개별 디코드가 U+FFFD인 토큰은 어떤 상태에서도 허용하지 않는다.
    후자는 UTF-8 조각이 완성되지 않은 채 FSM에 들어가기 때문이다.
    """
    out: list[int] = []
    for i, token in enumerate(vocab):
        if not token or "\ufffd" in token:
            continue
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
    """상태별 실제 token ID 마스크와 상태×토큰 전이를 미리 보관한다."""

    fsm: FSM
    states: list
    allowed: list
    index: dict
    masks: dict
    transitions: dict
    token_ids: tuple[int, ...]
    eos_id: int | None
    vocab_size: int

    def allowed_for(self, states, *, include_eos: bool = True) -> list[int]:
        allowed = self.index[states]
        if include_eos or self.eos_id is None:
            return list(allowed)
        return [token_id for token_id in allowed if token_id != self.eos_id]

    def mask(self, states, device=None, *, include_eos: bool = True) -> torch.Tensor:
        mask = self.masks[states]
        if not include_eos and self.eos_id is not None:
            mask = mask.clone()
            mask[self.eos_id] = False
        if device is not None and mask.device != torch.device(device):
            return mask.to(device=device)
        return mask

    def next_state(self, states, token_id: int):
        if token_id == self.eos_id:
            return None
        return self.transitions.get(states, {}).get(token_id)


def build_vocab_index(
    fsm: FSM,
    vocab: list[str],
    *,
    token_ids: list[int] | None = None,
    eos_id: int | None = None,
    vocab_size: int | None = None,
    device="cpu",
) -> VocabIndex:
    """전체 어휘를 한 번 훑어 수락 도달 가능 상태의 색인을 만든다.

    빈 토큰과 U+FFFD를 내는 토큰은 제외한다. 시작 상태에서 실제 어휘로
    수락에 닿을 수 없으면 FSMError로 거부한다. 런타임은 allowed_tokens를
    호출하지 않고 사전 계산한 마스크와 전이만 조회한다.
    """
    if token_ids is None:
        token_ids = list(range(len(vocab)))
    if len(token_ids) != len(vocab):
        raise ValueError("token_ids와 vocab의 길이가 다르다")
    if len(set(token_ids)) != len(token_ids):
        raise ValueError("token_ids에 중복이 있다")
    if vocab_size is None:
        highest = max([*token_ids, *([eos_id] if eos_id is not None else [])], default=-1)
        vocab_size = highest + 1
    if any(type(token_id) is not int or token_id < 0 or token_id >= vocab_size
           for token_id in token_ids):
        raise ValueError("token_ids가 어휘 범위를 벗어났다")
    if eos_id is not None and (type(eos_id) is not int or eos_id < 0
                               or eos_id >= vocab_size):
        raise ValueError("eos_id가 어휘 범위를 벗어났다")

    entries = [
        (token_id, text)
        for token_id, text in zip(token_ids, vocab)
        if token_id != eos_id and text and "\ufffd" not in text
    ]
    # 같은 글자를 여러 토큰에서 만나도 한 번만 옮긴다. 상태 객체는 같으면 한 개로
    # 보관해 전이 사전이 같은 상태를 서로 다른 객체로 다시 저장하지 않게 한다.
    transition_cache: dict[tuple[frozenset, str], frozenset | None] = {}
    completable_cache: dict[frozenset, bool] = {}
    state_cache: dict[frozenset, frozenset] = {fsm.start: fsm.start}

    def intern(states):
        if states is None:
            return None
        if states not in state_cache:
            state_cache[states] = states
        return state_cache[states]

    def step(states, char):
        key = (states, char)
        if key not in transition_cache:
            transition_cache[key] = intern(step_fsm(fsm, states, char))
        return transition_cache[key]

    def completable(states):
        if states not in completable_cache:
            completable_cache[states] = is_completable(fsm, states)
        return completable_cache[states]

    raw_transitions: dict[frozenset, dict[int, frozenset]] = {}
    queue = [fsm.start]
    seen = {fsm.start}
    while queue:
        states = queue.pop(0)
        transitions: dict[int, frozenset] = {}
        # 각 토큰을 이 상태에서 한 번만 훑고, 앞의 allowed_tokens 조회와
        # 결과 전이의 재계산을 별도로 하지 않는다.
        for token_id, text in entries:
            current = states
            for ch in text:
                current = step(current, ch)
                if current is None:
                    break
            if current is not None and completable(current):
                transitions[token_id] = current
                if current not in seen:
                    seen.add(current)
                    queue.append(current)
        raw_transitions[states] = transitions

    accepting = {
        states: is_accept(fsm, states)
        for states in raw_transitions
    }
    can_accept = {
        states for states, accepted in accepting.items() if accepted
    }
    # 역방향 간선에서 수락 도달 가능 상태를 한 번씩만 추가한다.
    reverse: dict[frozenset, list[frozenset]] = {
        states: [] for states in raw_transitions
    }
    for source, transitions in raw_transitions.items():
        for target in set(transitions.values()):
            reverse.setdefault(target, []).append(source)
    queue = list(can_accept)
    while queue:
        target = queue.pop()
        for source in reverse.get(target, ()):
            if source not in can_accept:
                can_accept.add(source)
                queue.append(source)
    if fsm.start not in can_accept:
        raise FSMError("이 어휘로 시작 상태에서 수락 상태에 도달할 수 없다")

    final_states: list[frozenset] = []
    final_index: dict[frozenset, list[int]] = {}
    queue = [fsm.start]
    final_seen = {fsm.start}
    while queue:
        states = queue.pop(0)
        allowed = [
            token_id for token_id, target in raw_transitions[states].items()
            if target in can_accept
        ]
        if eos_id is not None and accepting[states]:
            allowed.append(eos_id)
        allowed = sorted(set(allowed))
        final_states.append(states)
        final_index[states] = allowed
        for token_id in allowed:
            if token_id == eos_id:
                continue
            target = raw_transitions[states][token_id]
            if target not in final_seen:
                final_seen.add(target)
                queue.append(target)

    # 상태를 행으로 하는 하나의 텐서를 할당하면 상태 수만큼의 zeros 호출을 피한다.
    mask_storage = torch.zeros(
        (len(final_states), vocab_size), dtype=torch.bool, device=device
    )
    masks: dict[frozenset, torch.Tensor] = {}
    transitions_by_state: dict[frozenset, dict[int, frozenset]] = {}
    for row, states in enumerate(final_states):
        ids = final_index[states]
        if ids:
            mask_storage[row, torch.tensor(ids, dtype=torch.long, device=device)] = True
        masks[states] = mask_storage[row]
        transitions_by_state[states] = {
            token_id: raw_transitions[states][token_id]
            for token_id in ids if token_id != eos_id
        }
    return VocabIndex(
        fsm=fsm,
        states=final_states,
        allowed=[final_index[states] for states in final_states],
        index=final_index,
        masks=masks,
        transitions=transitions_by_state,
        token_ids=tuple(token_ids),
        eos_id=eos_id,
        vocab_size=vocab_size,
    )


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