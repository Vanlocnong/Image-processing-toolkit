"""Xanh khi mỗi Tool giữ tham số RIÊNG của nó."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from tool_mini import BlobMini   # noqa: E402


def test_hai_tool_khong_dung_chung_tham_so():
    a = BlobMini(min_area=5)
    b = BlobMini(min_area=500)
    assert a.get_param("min_area") == 5
    assert b.get_param("min_area") == 500


def test_doi_mot_tool_khong_anh_huong_tool_kia():
    a, b = BlobMini(), BlobMini()
    b.set_param("min_area", 77)
    assert a.get_param("min_area") == 10.0


def test_tool_moi_bat_dau_tu_mac_dinh():
    BlobMini(min_area=999)
    assert BlobMini().get_param("min_area") == 10.0
