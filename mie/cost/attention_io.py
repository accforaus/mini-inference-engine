"""ch06 HBM 접근량 모델의 표 출력."""

from sim.online_softmax import hbm_traffic_naive, hbm_traffic_tiled

__all__ = ["attention_io_table", "hbm_traffic_naive", "hbm_traffic_tiled"]

DEFAULT_DIM = 4
DEFAULT_SRAM = 16


def attention_io_table(seq: int, dim: int = DEFAULT_DIM, sram: int = DEFAULT_SRAM) -> dict:
    """순진·타일 구현의 HBM 접근량 두 행을 만든다."""
    columns = [
        {"name": "impl"},
        {"name": "seq", "unit": "token"},
        {"name": "dim", "unit": "head_dim"},
        {"name": "sram", "unit": "element"},
        {"name": "hbm_accesses", "unit": "access"},
    ]
    rows = [
        ["naive", seq, dim, sram, hbm_traffic_naive(seq, dim, sram)],
        ["tiled", seq, dim, sram, hbm_traffic_tiled(seq, dim, sram)],
    ]
    return {"columns": columns, "rows": rows}
