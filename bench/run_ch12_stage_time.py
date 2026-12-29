"""Measure single-request stage times for the ch12 feature combinations.

The record has one row per cumulative feature combination and exactly the
columns ``combo``, ``prefill``, ``decode``, ``sched``, ``other``, and ``total``.
The first combination is ``nocache`` with every optimization disabled.  Batch
size is fixed at one.  ``other`` is the residual after the three instrumented
stages, so the four stage values add up to the measured total.

The engine implementation is not changed.  Timers temporarily wrap the public
``step``/``step_logits`` methods (and the existing paged prefill/decode helpers
for that path), then restore them.  Prefill and decode measure model-step time;
``sched`` is the remaining time inside a normal ``step``.  Token selection is
temporarily wrapped through ``torch.argmax`` so both the generic and the special
paged paths charge that time to ``other``.  ``other`` is the residual including
tokenization, token selection, callbacks, and I/O, so the four stages add up to
the measured total.  Each combination gets one discarded warmup run and each
repeat rotates the combination order.
"""

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
from numbers import Real
from pathlib import Path
import shlex
import sys
import time

from bench import trials
from bench.run_ch12_ablation import cumulative_configs
from bench.threads import DEFAULT_THREADS, pinned_threads, thread_count, thread_metadata
from mie.prompts import FIXED_PROMPT

STAGE_NAMES = ("prefill", "decode", "sched", "other")
COLUMNS = ("combo", *STAGE_NAMES, "total")
BASELINE_COMBO = "nocache"
INPUT_ID = "ch12-stage-time-smollm2-135m-cpu"


def table_sha256(document: dict) -> str:
    """Hash the table JSON payload written beside its metadata sidecar."""
    payload = {"columns": document["columns"], "rows": document["rows"]}
    text = json.dumps(payload, ensure_ascii=False) + "\n"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _command(argv) -> str:
    arguments = list(sys.argv[1:] if argv is None else argv)
    return shlex.join(["python", "bench/run_ch12_stage_time.py", *arguments])


def _stamp_table(table: dict, argv) -> None:
    meta = dict(table.get("meta") or {})
    meta.setdefault("inputs", INPUT_ID)
    meta["command"] = _command(argv)
    meta["sha256"] = table_sha256(table)
    table["meta"] = meta


def _stamp_written_record(name: str, argv) -> None:
    from mie import report

    path = report.table_path(name)
    sidecar_path = Path(str(path) + ".meta.json")
    meta = json.loads(sidecar_path.read_text(encoding="utf-8"))
    meta.setdefault("inputs", INPUT_ID)
    meta["command"] = _command(argv)
    meta["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    sidecar_path.write_text(
        json.dumps(meta, ensure_ascii=False) + "\n", encoding="utf-8",
    )


def _number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name}는 유한한 숫자여야 한다: {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name}는 유한한 숫자여야 한다: {value!r}")
    return result


def stage_time_row(combo, prefill, decode, sched, other, total=None) -> dict:
    """Validate one stage-time row and compute its residual-consistent total."""
    values = {
        name: _number(value, name)
        for name, value in zip(STAGE_NAMES, (prefill, decode, sched, other))
    }
    if any(value < 0.0 for value in values.values()):
        raise ValueError("단계 시간은 0 이상이어야 한다")
    calculated = math.fsum(values.values())
    if total is None:
        total = calculated
    else:
        total = _number(total, "total")
        if total < 0.0 or not math.isclose(
            total, calculated, rel_tol=1e-9, abs_tol=1e-9
        ):
            raise ValueError(
                f"네 단계 시간의 합({calculated!r})이 total({total!r})과 다르다"
            )
    return {"combo": str(combo), **values, "total": float(total)}


def coerce_stage_row(value, combo=None) -> dict:
    """Read a row mapping or a six-item sequence in the fixed column order."""
    if isinstance(value, dict):
        row_combo = value.get("combo", combo)
        if row_combo is None:
            raise ValueError("stage-time 행에 combo가 없다")
        if combo is not None and str(row_combo) != str(combo):
            raise ValueError(f"측정 표본의 combo가 달라졌다: {row_combo!r} != {combo!r}")
        try:
            return stage_time_row(
                row_combo,
                value["prefill"], value["decode"], value["sched"],
                value["other"], value.get("total"),
            )
        except KeyError as exc:
            raise ValueError(f"stage-time 행에 열이 없다: {exc.args[0]}") from exc
    if isinstance(value, (list, tuple)) and len(value) == len(COLUMNS):
        return stage_time_row(*value)
    raise TypeError("stage-time 행은 mapping 또는 6개 열의 sequence여야 한다")


def _sample_list(value) -> list:
    if isinstance(value, dict) and "samples" in value:
        value = value["samples"]
    if isinstance(value, dict):
        return [value]
    if isinstance(value, (list, tuple)):
        if len(value) == len(COLUMNS) and not isinstance(value[0], (dict, list, tuple)):
            return [value]
        return list(value)
    raise TypeError("측정 표본은 행 또는 행 목록이어야 한다")


def build_stage_time_table(measurements, meta=None) -> dict:
    """Average repeated rows while retaining every sample for Amdahl variance."""
    if isinstance(measurements, dict):
        items = list(measurements.items())
    else:
        grouped = {}
        for value in measurements:
            row = coerce_stage_row(value)
            grouped.setdefault(row["combo"], []).append(row)
        items = list(grouped.items())
    if not items:
        raise ValueError("stage-time 측정이 비어 있다")

    normalised = {}
    rows = []
    for combo, raw_samples in items:
        samples = [
            coerce_stage_row(sample, combo)
            for sample in _sample_list(raw_samples)
        ]
        if not samples:
            raise ValueError(f"{combo}의 측정 표본이 비어 있다")
        normalised[combo] = samples
        means = {
            name: math.fsum(sample[name] for sample in samples) / len(samples)
            for name in (*STAGE_NAMES, "total")
        }
        rows.append(stage_time_row(combo, **means))

    output_meta = dict(meta or {})
    output_meta["batch_size"] = 1
    output_meta.setdefault("repeats", len(normalised[items[0][0]]))
    output_meta["measurements"] = normalised
    columns = [{"name": "combo"}] + [
        {"name": name, "unit": "s"} for name in (*STAGE_NAMES, "total")
    ]
    return {
        "columns": columns,
        "rows": [[row[name] for name in COLUMNS] for row in rows],
        "meta": output_meta,
    }


def _is_cuda_device(device) -> bool:
    if isinstance(device, str):
        return device == "cuda" or device.startswith("cuda:")
    return getattr(device, "type", None) == "cuda"


def _cuda_synchronize(device) -> None:
    import torch
    torch.cuda.synchronize(device)


@contextmanager
def _timed_engine(engine, clock, *, device="cpu", sync=None):
    """Temporarily add timers without changing the engine's implementation.

    Only CUDA measurements wait for outstanding GPU work before a frame's end
    clock is read.  CPU runs add no synchronize call.
    """
    records = {"prefill": 0.0, "decode": 0.0, "sched": 0.0, "other": 0.0}
    original_step = getattr(engine, "step", None)
    original_step_logits = getattr(engine, "step_logits", None)
    original_special = getattr(engine, "_generate_paged_special", None)
    active = []
    sync_fn = None
    if _is_cuda_device(device):
        sync_fn = sync if sync is not None else (lambda: _cuda_synchronize(device))

    def finish_frame(started, frame, phase):
        active.pop()
        if sync_fn is not None:
            sync_fn()
        elapsed = clock() - started
        own = max(0.0, elapsed - frame["accounted"])
        records[phase] += own
        if active:
            active[-1]["accounted"] += elapsed

    method_originals = []

    def wrap_sched_method(cls, name):
        original = getattr(cls, name, None)
        if not callable(original):
            return

        def timed_sched(*args, **kwargs):
            started = clock()
            frame = {"accounted": 0.0}
            active.append(frame)
            try:
                return original(*args, **kwargs)
            finally:
                finish_frame(started, frame, "sched")

        method_originals.append((cls, name, original))
        setattr(cls, name, timed_sched)

    if callable(original_step) and callable(original_step_logits):
        def timed_logits(requests):
            phase = "prefill"
            if requests and getattr(requests[0], "generated", []):
                phase = "decode"
            started = clock()
            frame = {"accounted": 0.0}
            active.append(frame)
            try:
                return original_step_logits(requests)
            finally:
                finish_frame(started, frame, phase)

        def timed_step(requests):
            started = clock()
            frame = {"accounted": 0.0}
            active.append(frame)
            try:
                return original_step(requests)
            finally:
                finish_frame(started, frame, "sched")

        engine.step = timed_step
        engine.step_logits = timed_logits

    if callable(original_special):
        def timed_special_generate(*args, **kwargs):
            started = clock()
            frame = {"accounted": 0.0}
            active.append(frame)
            try:
                return original_special(*args, **kwargs)
            finally:
                finish_frame(started, frame, "sched")

        engine._generate_paged_special = timed_special_generate

    module_originals = {}
    scheduler = None
    original_schedule = None
    try:
        from mie.engine import paged_serve
    except ImportError:
        paged_serve = None
    from mie.kv import paged_cache as offline_paged_cache
    from mie.kv.block_allocator import BlockAllocator

    wrap_sched_method(offline_paged_cache.PagedKVCache, "__init__")
    wrap_sched_method(BlockAllocator, "allocate")
    if paged_serve is not None:
        wrap_sched_method(paged_serve.PagedKVCache, "__init__")
        for name, phase in (
            ("_prefill_step", "prefill"),
            ("_decode_step", "decode"),
            ("_prepare", "sched"),
            ("_release", "sched"),
        ):
            original = getattr(paged_serve, name, None)
            if not callable(original):
                continue
            module_originals[name] = original

            def timed_special(*args, _original=original, _phase=phase, **kwargs):
                started = clock()
                frame = {"accounted": 0.0}
                active.append(frame)
                try:
                    return _original(*args, **kwargs)
                finally:
                    finish_frame(started, frame, _phase)

            setattr(paged_serve, name, timed_special)

        scheduler = getattr(paged_serve, "ChunkedPrefillPolicy", None)
        original_schedule = getattr(scheduler, "schedule", None)
        if callable(original_schedule):
            def timed_schedule(*args, _original=original_schedule, **kwargs):
                started = clock()
                frame = {"accounted": 0.0}
                active.append(frame)
                try:
                    return _original(*args, **kwargs)
                finally:
                    finish_frame(started, frame, "sched")

            scheduler.schedule = timed_schedule

    import torch

    original_argmax = getattr(torch, "argmax", None)
    if callable(original_argmax):
        def timed_argmax(*args, **kwargs):
            started = clock()
            frame = {"accounted": 0.0}
            active.append(frame)
            try:
                return original_argmax(*args, **kwargs)
            finally:
                finish_frame(started, frame, "other")

        torch.argmax = timed_argmax

    try:
        yield records
    finally:
        if callable(original_argmax):
            torch.argmax = original_argmax
        for cls, name, original in reversed(method_originals):
            setattr(cls, name, original)
        if callable(original_step):
            engine.step = original_step
        if callable(original_step_logits):
            engine.step_logits = original_step_logits
        if callable(original_special):
            engine._generate_paged_special = original_special
        if paged_serve is not None:
            for name, original in module_originals.items():
                setattr(paged_serve, name, original)
        if scheduler is not None and callable(original_schedule):
            scheduler.schedule = original_schedule


def _measure_engine(
    engine, combo: str, clock, prompt_ids, output_len: int,
    *, device=None, sync=None,
) -> dict:
    if device is None:
        model = getattr(engine, "model", None)
        device = getattr(model, "device", "cpu")
    with _timed_engine(engine, clock, device=device, sync=sync) as records:
        started = clock()
        token_times = []

        def on_token(_token):
            token_times.append(clock())

        engine.generate(list(prompt_ids), output_len, on_token=on_token)
        ended = clock()

    total = ended - started
    if any(records.values()):
        prefill = records["prefill"]
        decode = records["decode"]
        sched = records["sched"]
    else:
        if not token_times:
            raise ValueError("생성 콜백에서 토큰 시각을 읽을 수 없다")
        prefill = token_times[0] - started
        decode = token_times[-1] - token_times[0] if len(token_times) > 1 else 0.0
        sched = 0.0
    other = total - math.fsum((prefill, decode, sched))
    if other < 0.0:
        if other > -1e-8:
            other = 0.0
        else:
            raise ValueError("단계 시간 합계가 전체 지연을 초과했다")
    return stage_time_row(combo, prefill, decode, sched, other, total=total)


def measure_configuration(
    model,
    flags,
    prompt_ids,
    output_len: int,
    *,
    combo: str,
    engine_cls=None,
    config_factory=None,
    config_kwargs=None,
    clock=None,
    device=None,
    sync=None,
) -> dict:
    """Measure one fresh engine instance for one feature combination."""
    if engine_cls is None:
        from mie.engine.engine import Engine
        engine_cls = Engine
    if config_factory is None:
        from mie.engine.engine import EngineConfig
        config_factory = EngineConfig
    config_kwargs = dict(config_kwargs or {})
    engine_flags = {name: value for name, value in flags.items() if name != "static"}
    config = config_factory(**engine_flags, **config_kwargs)
    engine = engine_cls(model, config)
    clock = clock or time.perf_counter
    return _measure_engine(
        engine, combo, clock, prompt_ids, output_len,
        device=device, sync=sync,
    )


def run_stage_time(
    model,
    prompt_ids,
    output_len: int = 4,
    *,
    repeats: int = 3,
    engine_cls=None,
    config_factory=None,
    config_kwargs=None,
    clock=None,
    measure_fn=None,
    device=None,
    sync=None,
) -> dict:
    """Run all cumulative combinations and return repeated stage-time rows."""
    if type(output_len) is not int or output_len < 1:
        raise ValueError("output_len은 1 이상의 정수여야 한다")
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats는 1 이상의 정수여야 한다")
    prompt_ids = list(prompt_ids)
    if not prompt_ids:
        raise ValueError("프롬프트 토큰은 비어 있을 수 없다")
    configs = list(cumulative_configs())

    def measure(flags, combo):
        if measure_fn is None:
            return measure_configuration(
                model, flags, prompt_ids, output_len, combo=combo,
                engine_cls=engine_cls, config_factory=config_factory,
                config_kwargs=config_kwargs, clock=clock,
                device=device, sync=sync,
            )
        return measure_fn(
            model, flags, prompt_ids, output_len, combo=combo,
            config_kwargs=config_kwargs, clock=clock,
        )

    warmup_order = []
    for _step, flags, combo in configs:
        measure(flags, combo)
        warmup_order.append(combo)

    measurements = {combo: [] for _step, _flags, combo in configs}
    round_order = []
    for round_index in range(repeats):
        shifted = round_index % len(configs)
        order = configs[shifted:] + configs[:shifted]
        round_order.append([combo for _step, _flags, combo in order])
        for _step, flags, combo in order:
            sample = measure(flags, combo)
            measurements[combo].append(coerce_stage_row(sample, combo))
    return build_stage_time_table(measurements, meta={
        "batch_size": 1,
        "repeats": repeats,
        "prompt_tokens": len(prompt_ids),
        "output_tokens": output_len,
        "warmup": warmup_order,
        "round_order": round_order,
    })


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run_ch12_stage_time.py", allow_abbrev=False)
    parser.add_argument("--model", default="smollm2-135m")
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=thread_count, default=DEFAULT_THREADS)
    parser.add_argument("--prompt", default=FIXED_PROMPT)
    parser.add_argument("--max-new-tokens", "--output-len", dest="output_len", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--token-budget", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--num-blocks", type=int, default=2048)
    parser.add_argument("--table-out", default=None, help="$EVIDENCE_TABLE_DIR/<이름>에 표를 쓴다")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    trials.add_argument(parser)
    args = parser.parse_args(argv)
    if args.trials != 1:
        result = trials.run_command(main, argv, args, parser)
        if result == 0 and args.table_out is not None:
            _stamp_written_record(args.table_out, argv)
        return result
    for option, value in (
        ("--max-new-tokens", args.output_len),
        ("--repeats", args.repeats),
        ("--token-budget", args.token_budget),
        ("--block-size", args.block_size),
        ("--num-blocks", args.num_blocks),
    ):
        if value < 1:
            parser.error(f"{option}는 1 이상이어야 하다: {value}")
    if args.device == "cuda":
        import torch
        if not torch.cuda.is_available():
            print("cuda를 쓸 수 없다: torch.cuda.is_available()이 거짓이다(CPU로 바꾸지 않는다)", file=sys.stderr)
            return 1

    try:
        with pinned_threads(args.threads):
            from mie.cli import _load_engine_and_tokenizer
            model, _cfg, tokenizer = _load_engine_and_tokenizer(args.model, args.dtype, args.device)
            prompt_ids = tokenizer.encode(args.prompt)
            if not prompt_ids:
                raise ValueError("프롬프트의 토큰 인코딩이 비어 있다")
            table = run_stage_time(
                model, prompt_ids, args.output_len, repeats=args.repeats,
                config_kwargs={
                    "token_budget": args.token_budget,
                    "block_size": args.block_size,
                    "num_blocks": args.num_blocks,
                },
                device=args.device,
            )
            table["meta"]["threads"] = thread_metadata(args.threads)
            _stamp_table(table, argv)
    except (OSError, TypeError, ValueError, RuntimeError, KeyError) as exc:
        parser.error(str(exc))

    if args.table_out is not None:
        from mie import report
        try:
            report.write_table(args.table_out, table["columns"], table["rows"], table.get("meta"))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    print(json.dumps(table, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
