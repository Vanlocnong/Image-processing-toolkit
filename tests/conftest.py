"""Chung cho mọi test: bảng tên trường RAW riêng của người dùng trên máy này (nếu có) không được làm đổi kết quả test."""
import pytest


@pytest.fixture(autouse=True)
def no_user_raw_names(monkeypatch, tmp_path_factory):
    monkeypatch.setenv("VISION_RAW_NAMES", str(tmp_path_factory.getbasetemp() / "khong_co.json"))
