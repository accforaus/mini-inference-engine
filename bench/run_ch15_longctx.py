"""ch15 긴 문맥 계산·측정 표의 진입점.

rope는 SmolLM2 fixture config에서 head_dim과 rope_theta를 읽어 차원별 파장을
계산한다. passkey·ppl·kv-bytes는 같은 측정을 mie eval/generate로 위임한다.
"""

import argparse
import json
import sys
from pathlib import Path

from mie.config import ModelConfig
from mie.report import write_table
from mie.rope_scaling import rope_angles, rope_wavelengths

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "tests" / "fixtures" / "configs" / "smollm2-135m" / "config.json"


def rope_table(config_path: Path = DEFAULT_CONFIG) -> dict:
    cfg = ModelConfig.from_hf(config_path)
    angles = rope_angles(cfg.head_dim, cfg.rope_theta)
    wavelengths = rope_wavelengths(cfg.head_dim, cfg.rope_theta)
    return {
        "columns": [{"name": "dimension"}, {"name": "wavelength", "unit": "token"}],
        "rows": [
            {"dimension": 2 * index, "wavelength": wavelength}
            for index, wavelength in enumerate(wavelengths)
        ],
        "angles": angles,
        "head_dim": cfg.head_dim,
        "theta": cfg.rope_theta,
    }


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("passkey", "ppl", "kv-bytes"):
        from mie import cli

        mode = argv[0]
        rest = argv[1:]
        if mode == "passkey":
            return cli.main(["eval", "passkey", *rest])
        if mode == "ppl":
            return cli.main(["eval", "ppl", *rest])
        return cli.main(["generate", *rest])

    parser = argparse.ArgumentParser(prog="run_ch15_longctx.py")
    parser.add_argument("mode", choices=["rope"])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--table-out", default=None, help="$EVIDENCE_TABLE_DIR/<이름>에 표를 쓴다")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    doc = rope_table(args.config)
    if args.table_out:
        try:
            write_table(
                args.table_out, doc["columns"][:2],
                [[row["dimension"], row["wavelength"]] for row in doc["rows"]],
                meta={
                    "angles": doc["angles"],
                    "head_dim": doc["head_dim"],
                    "theta": doc["theta"],
                },
            )
        except ValueError as e:
            parser.error(str(e))
    if args.json:
        # 표 레코드 소비 도구가 rows와 columns를 그대로 읽는다.
        # stdout.value 계약(evidence.py 285-299): 주값은 첫 행의 wavelength(unit token).
        print(json.dumps({"columns": doc["columns"][:2], "rows": doc["rows"],
                          "value": doc["rows"][0]["wavelength"]},
                         ensure_ascii=False, allow_nan=False))
    else:
        print("dimension\twavelength")
        for row in doc["rows"]:
            print(f"{row['dimension']}\t{row['wavelength']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
