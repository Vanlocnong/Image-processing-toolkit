"""Một lớp Tool tối giản (bản tự viết cho bài tập) có set_param / get_param, giống ý tưởng buổi 10."""


class ToolMini:
    name = "ToolMini"
    DEFAULTS = {}          # lớp con ghi đè: {tên: giá trị mặc định}
    _params = {}           # giá trị tham số hiện tại

    def __init__(self, **params):
        for k, v in self.DEFAULTS.items():
            self._params.setdefault(k, v)
        for k, v in params.items():
            self.set_param(k, v)

    def set_param(self, name, value):
        if name not in self.DEFAULTS:
            raise TypeError(f"{self.name} không có tham số {name!r}")
        self._params[name] = value

    def get_param(self, name):
        return self._params[name]


class BlobMini(ToolMini):
    """Đếm vùng có diện tích ≥ min_area (đã đếm sẵn diện tích các vùng để bài tập gọn)."""
    name = "BlobMini"
    DEFAULTS = {"min_area": 10.0}

    def run(self, areas):
        return [a for a in areas if a >= self.get_param("min_area")]
