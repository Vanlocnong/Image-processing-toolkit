"""Tool — đơn vị xử lý độc lập (giống tư duy Cognex).

Mỗi Tool nhận: ảnh xám + ROI (tùy chọn) + tham số (truyền vào __init__),
và trả về ToolResult có cấu trúc: giá trị đo, pass/fail, tọa độ, overlay debug.

Cách viết Tool mới (chuẩn hóa ở buổi 10):

    class MyTool(Tool):
        name = "MyTool"                                   # tên duy nhất, dùng trong file JSON
        ROI_TYPES = (RectROI, RotatedRectROI)             # loại ROI nhận được; () = mọi loại
        PARAMS = (
            Param("sigma", "float", 1.0, label="σ (px)", minimum=0, maximum=10),
            Param("mode", "choice", "edges", choices=("edges", "pair")),
        )
        def _configure(self): ...                         # (tùy chọn) kiểm tra chéo + tính sẵn từ tham số
        def _process(self, image, roi) -> ToolResult: ...

    MyTool(sigma=2)              # tham số chỉ truyền theo TÊN; sai tên / sai khoảng ⇒ lỗi ngay ở đây
    tool.set_params(sigma=3)     # đổi tham số sau khi tạo: kiểm tra lại, sai thì giữ nguyên giá trị cũ
    tool.get_params()            # {"sigma": 3.0, "mode": "edges"}
    Tool.from_dict(tool.to_dict())   # lưu / nạp JSON
"""
from __future__ import annotations

import base64
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any, ClassVar

import cv2
import numpy as np

from .params import Param
from .roi import ROI
from .terminals import Terminal
from .transform import Transform2D


@dataclass
class Graphic:
    """Một nét vẽ kết quả dạng vector, tọa độ ảnh (x, y) lẻ được, quy ước tâm pixel là số nguyên.

    Khác `overlay` (ảnh raster đã vẽ sẵn): GUI tự vẽ Graphic lên trên ảnh nên phóng to 20× vẫn nét,
    thấy rõ vị trí subpixel. Giống "graphics" mà mỗi tool VisionPro trả về.

    kind    "polyline" (nối các điểm), "polygon" (polyline khép kín), "cross" (dấu + tại từng điểm),
            "xmark" (dấu × tại từng điểm: Finder dùng cho điểm ngoại lai, buổi 5)
    points  danh sách (x, y)
    color   (R, G, B)
    label   chữ ghi chú, có thể rỗng (" " = chỉ hiện tên bước). DÒNG ĐẦU là số chính (luôn hiện), các dòng sau chỉ hiện ở chế độ "Đầy đủ"

    Các trường dưới chỉ để GUI sắp chữ (buổi 15 bổ sung), không ảnh hưởng số đo:
    detail  True = cả nhãn này là chi tiết phụ, chỉ hiện ở chế độ "Đầy đủ" (vd. vị trí từng cạnh khi đã có bề rộng)
    step    tên bước Pipeline sinh ra nét này (Pipeline tự điền); nhãn đầu tiên của bước mang tên bước làm tiêu đề
    note    dòng cảnh báo luôn hiện, vd. "KHÔNG ĐẠT · giới hạn 23.900 … 24.100"
    ok      True/False = đã so dung sai; None = chưa gauge
    """
    kind: str
    points: list[tuple[float, float]]
    color: tuple[int, int, int] = (0, 255, 0)
    label: str = ""
    detail: bool = False
    step: str = ""
    note: str = ""
    ok: bool | None = None


@dataclass
class ToolResult:
    tool_name: str
    success: bool = True                       # Tool chạy được hay không (khác pass/fail)
    passed: bool | None = None                 # Kết quả so dung sai; None = chưa gauge
    values: dict[str, Any] = field(default_factory=dict)   # giá trị đo: {"mean": 127.3, ...}
    points: list[tuple[float, float]] = field(default_factory=list)  # tọa độ tìm được (x, y)
    overlay: np.ndarray | None = None          # ảnh BGR vẽ kết quả để debug
    graphics: list[Graphic] = field(default_factory=list)  # nét vẽ vector cho GUI
    message: str = ""
    elapsed_ms: float = 0.0
    # Tư thế (pose) của vật tìm được: gốc tọa độ + góc, dùng làm nguồn cho Fixture (buổi 11).
    # None = tool này không "định vị" được (Histogram, Caliper) hoặc không tìm thấy.
    #   PatternMatch: tâm + góc của kết quả tốt nhất · LineFinder: điểm trên đường + góc đường
    #   CircleFinder / Blob: chỉ vị trí (tâm), góc = 0 (vòng tròn / blob không cho góc tin cậy)
    pose: Transform2D | None = None
    # Đầu ra do code trong job thêm vào `values` (buổi 23): tên → đơn vị. Có tên ở đây = số do code tính, không phải do tool đo.
    code_units: dict[str, str] = field(default_factory=dict)
    # Ảnh mới do tool tạo ra (ImageConvert, buổi 26): các bước phía dưới trong job nhận ảnh này. Khác overlay: overlay chỉ để nhìn.
    image: np.ndarray | None = None

    def __getitem__(self, key: str) -> Any:
        return self.values[key]

    def to_dict(self, arrays: bool = False) -> dict:
        """Dict thuần (ghi JSON được) để log kết quả. Bỏ overlay (ảnh).

        arrays=False: bỏ các mảng dài (profile, histogram...) vì log CSV/JSON mỗi lần chạy không cần.
        """
        return {"tool": self.tool_name, "success": self.success, "passed": self.passed,
                "message": self.message, "elapsed_ms": round(self.elapsed_ms, 3),
                "values": jsonable(self.values, arrays), "points": jsonable(self.points, arrays),
                "pose": self.pose.to_dict() if self.pose is not None else None}


def jsonable(obj: Any, arrays: bool = True) -> Any:
    """Đổi đệ quy kiểu numpy / tuple / dataclass sang kiểu JSON (float, int, list, dict, str, None).

    json.dumps không biết np.float64, np.ndarray: phải đổi trước. Mảng numpy nhiều hơn 16 phần tử bị bỏ
    (thành None) khi arrays=False.
    """
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if not arrays and isinstance(v, np.ndarray) and v.size > 16:
                continue
            out[str(k)] = jsonable(v, arrays)
        return out
    if isinstance(obj, (list, tuple)):
        return [jsonable(v, arrays) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist(), arrays)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, ROI):                       # trước dataclass: ROI cũng là dataclass nhưng cần thêm "type"
        return obj.to_dict()
    if is_dataclass(obj) and not isinstance(obj, type):
        return jsonable(asdict(obj), arrays)
    return obj


def encode_image(img: np.ndarray) -> str:
    """Ảnh 2D → chuỗi base64 của file PNG (nén không mất dữ liệu, giữ được uint16). Để nhét ảnh mẫu vào JSON."""
    ok, buf = cv2.imencode(".png", np.ascontiguousarray(img))
    if not ok:
        raise ValueError("Không mã hóa được ảnh sang PNG")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def decode_image(text: str) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(base64.b64decode(text), np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Chuỗi base64 không phải ảnh PNG hợp lệ")
    return img


class Tool(ABC):
    """Lớp cơ sở của mọi Tool.

    Ba thuộc tính LỚP (ClassVar: khai báo một lần cho cả loại Tool, không phải cho từng đối tượng):
        name       tên, cũng là khóa trong sổ đăng ký Tool._registry (from_dict tra tên → lớp)
        PARAMS     danh sách Param: nguồn duy nhất về tham số (mặc định, khoảng hợp lệ, nhãn GUI)
        OLD_FILE_PARAMS  {tên: giá trị} cho tham số thêm SAU khi đã có file lưu: file cũ thiếu tham số đó thì
                   dùng giá trị này thay cho mặc định mới, để job đã lưu không tự đổi số đo.
        ROI_TYPES  các lớp ROI nhận được; () = mọi loại. ROI_REQUIRED = True nếu bắt buộc có ROI.
        OUTPUTS    các đầu ra hiện trên cây tool (buổi 20): tên + kiểu, để nối dây sang bước sau

    Giá trị tham số lưu thành thuộc tính ĐỐI TƯỢNG (self.sigma...), mỗi Tool một bản riêng.
    """
    name: ClassVar[str] = "Tool"
    PARAMS: ClassVar[tuple[Param, ...]] = ()
    OLD_FILE_PARAMS: ClassVar[dict[str, Any]] = {}
    ROI_TYPES: ClassVar[tuple[type, ...]] = ()
    ROI_REQUIRED: ClassVar[bool] = False
    OUTPUTS: ClassVar[tuple[Terminal, ...]] = ()
    changes_image: ClassVar[bool] = False       # True = trả về ảnh mới ở ToolResult.image cho các bước phía dưới (buổi 26)
    _registry: ClassVar[dict[str, type["Tool"]]] = {}

    def __init_subclass__(cls, **kw):
        """Chạy khi Python đọc xong định nghĩa một lớp con: tự đăng ký nếu lớp đó tự đặt `name`.
        (_FinderBase không đặt name ⇒ không đăng ký: nó chỉ là phần chung, không chạy riêng được.)"""
        super().__init_subclass__(**kw)
        if "name" in cls.__dict__:
            if cls.name in Tool._registry and Tool._registry[cls.name] is not cls:
                raise TypeError(f"Trùng tên Tool {cls.name!r}")
            Tool._registry[cls.name] = cls
        names = [p.name for p in cls.PARAMS]
        if len(names) != len(set(names)):
            raise TypeError(f"{cls.__name__}: PARAMS có tên trùng nhau")

    def __init__(self, **params):
        """Chỉ nhận tham số theo tên (keyword). Vì sao: thứ tự trong PARAMS có thể đổi khi thêm tham số;
        gọi BlobTool("dark") thì "dark" là tham số nào phụ thuộc thứ tự đó, còn BlobTool(polarity="dark") thì không."""
        for p in self.PARAMS:                     # gán mặc định trước, rồi set_params kiểm tra + ghi đè
            setattr(self, p.name, p.default)
        self.set_params(**params)

    # --- tham số ---------------------------------------------------------------------------------
    @classmethod
    def param(cls, name: str) -> Param:
        for p in cls.PARAMS:
            if p.name == name:
                return p
        raise KeyError(name)

    @classmethod
    def defaults(cls) -> dict:
        return {p.name: p.default for p in cls.PARAMS}

    def get_params(self) -> dict:
        return {p.name: getattr(self, p.name) for p in self.PARAMS}

    def set_params(self, **params) -> None:
        """Đổi một hoặc nhiều tham số. Kiểu "giao dịch": kiểm tra xong TẤT CẢ mới áp dụng; nếu _configure
        báo lỗi (kiểm tra chéo, vd angle_max < angle_min) thì trả lại giá trị cũ. Tool không bao giờ bị kẹt
        ở trạng thái nửa cũ nửa mới."""
        known = {p.name: p for p in self.PARAMS}
        unknown = [k for k in params if k not in known]
        if unknown:
            raise TypeError(f"{self.name} không có tham số {unknown}. Có: {list(known)}")
        new = {k: known[k].validate(v) for k, v in params.items()}
        old = self.get_params()
        for k, v in new.items():
            setattr(self, k, v)
        try:
            self._configure()
        except Exception:
            for k, v in old.items():
                setattr(self, k, v)
            self._configure()
            raise

    def _configure(self) -> None:
        """Lớp con ghi đè: kiểm tra liên quan nhiều tham số + tính sẵn những thứ suy ra từ tham số.
        Được gọi sau mỗi lần tham số đổi."""

    @property
    def wants_bayer(self) -> bool:
        """True = tool chờ ảnh Bayer chưa đổi sang xám (buổi 26)."""
        return False

    def why_not_linkable(self, name: str) -> str:
        """Lý do riêng của tool này khiến một tham số dạng số không nhận dây được. Rỗng = được."""
        return ""

    def outputs(self, field: str | None = None) -> tuple[Terminal, ...]:
        """Đầu ra với tham số hiện tại. Lớp con ghi đè khi đầu ra phụ thuộc tham số (Caliper: chỉ mode "pair" mới có bề rộng).
        `field` chỉ dùng cho ResultTool."""
        return self.OUTPUTS

    # --- lưu / nạp -------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        """{"tool": "Caliper", "params": {...}, "state": {...}}. state = dữ liệu đã "dạy" (mẫu của PatternMatch)."""
        d = {"tool": self.name, "params": jsonable(self.get_params())}
        state = self._get_state()
        if state:
            d["state"] = state
        return d

    @staticmethod
    def from_dict(d: dict) -> "Tool":
        cls = Tool._registry.get(d.get("tool"))
        if cls is None:
            raise ValueError(f"Không biết Tool {d.get('tool')!r}. Có: {sorted(Tool._registry)}")
        return cls._from_parts({**cls.OLD_FILE_PARAMS, **d.get("params", {})}, d.get("state", {}))

    @classmethod
    def _from_parts(cls, params: dict, state: dict) -> "Tool":
        return cls(**params)

    def _get_state(self) -> dict:
        return {}

    def __repr__(self) -> str:
        ps = ", ".join(f"{k}={v!r}" for k, v in self.get_params().items())
        return f"{type(self).__name__}({ps})"

    # --- chạy ------------------------------------------------------------------------------------
    def run(self, image: np.ndarray, roi: ROI | None = None) -> ToolResult:
        """Điểm vào chung: kiểm tra ảnh + loại ROI, đo thời gian, bắt lỗi."""
        t0 = time.perf_counter()
        try:
            image = self.validate_image(image)
            self.check_roi(roi)
            result = self._process(image, roi)
        except Exception as exc:  # lỗi của tool không làm sập cả pipeline
            result = ToolResult(self.name, success=False, message=f"{type(exc).__name__}: {exc}")
        result.elapsed_ms = (time.perf_counter() - t0) * 1000
        return result

    @classmethod
    def accepts(cls, roi_type: type) -> bool:
        return not cls.ROI_TYPES or issubclass(roi_type, cls.ROI_TYPES)

    def check_roi(self, roi: ROI | None) -> None:
        """Một chỗ duy nhất kiểm tra loại ROI (trước đây mỗi Tool tự isinstance, thông báo mỗi nơi một kiểu)."""
        wanted = " hoặc ".join(c.__name__ for c in self.ROI_TYPES)
        if roi is None:
            if self.ROI_REQUIRED:
                raise TypeError(f"{self.name} cần ROI loại {wanted}")
            return
        if not isinstance(roi, ROI):
            raise TypeError(f"roi phải là một ROI, nhận được {type(roi).__name__}")
        if not self.accepts(type(roi)):
            raise TypeError(f"{self.name} cần {wanted}, nhận được {type(roi).__name__}")

    @staticmethod
    def validate_image(image: np.ndarray) -> np.ndarray:
        """Chỉ nhận ảnh xám 2D (uint8 hoặc uint16)."""
        if not isinstance(image, np.ndarray):
            raise TypeError("image phải là numpy.ndarray")
        if image.ndim != 2:
            raise ValueError(f"Cần ảnh xám 2D, nhận được shape {image.shape}")
        if image.dtype not in (np.uint8, np.uint16):
            raise TypeError(f"Chỉ hỗ trợ uint8/uint16, nhận được {image.dtype}")
        return image

    @abstractmethod
    def _process(self, image: np.ndarray, roi: ROI | None) -> ToolResult:
        """Thuật toán chính của Tool."""


class ResultTool(Tool):
    """Tool nhận KẾT QUẢ các bước trước thay vì ảnh (buổi 12, Gauge). Vẫn là Tool nên dùng chung PARAMS, JSON, registry.

    Lớp con viết `_process_results(results, field, calib)` và `check_sources(n, field)`. Pipeline gọi `run_results`.
    """

    @property
    def needs_calibration(self) -> bool:
        """True = phải có hiệu chuẩn pixel → mm mới đo được (buổi 18)."""
        return False

    def check_sources(self, n: int, field: str | None) -> None:
        """Ném ValueError nếu số nguồn / field không hợp với tham số hiện tại. Gọi lúc dựng Pipeline và lúc chạy."""

    def source_terminals(self, field: str | None) -> tuple[Terminal, ...]:
        """Các đầu vào, theo đúng thứ tự `sources` của bước."""
        return ()

    def _process(self, image, roi):
        raise ValueError(f"{self.name} đo từ kết quả các bước khác, không chạy trực tiếp trên ảnh: dùng trong Pipeline")

    @abstractmethod
    def _process_results(self, results: list[ToolResult], field: str | None, calib=None) -> ToolResult:
        """Thuật toán chính."""

    def run_results(self, results: list[ToolResult], field: str | None = None, calib=None) -> ToolResult:
        """Như Tool.run: đo thời gian, bắt lỗi. Không ra số ⇒ success=False (không phải "không đạt").
        calib: Calibration (calibration/pixel_to_mm.py) hoặc None."""
        t0 = time.perf_counter()
        try:
            r = self._process_results(results, field, calib)
        except Exception as exc:
            r = ToolResult(self.name, success=False, message=f"{type(exc).__name__}: {exc}")
        r.elapsed_ms = (time.perf_counter() - t0) * 1000
        return r


class GeometryTool(ResultTool):
    """Tool DỰNG hình mới (đường, vòng tròn, giao điểm) từ kết quả các bước trước (buổi 25). Khác Gauge: kết quả là hình có vị trí để bước sau
    dùng tiếp, không có ĐẠT / KHÔNG ĐẠT.

    Lớp con viết `_build(results, T, size)`. Pipeline gọi `run_geometry`."""

    @property
    def placed(self) -> bool:
        """True = hình đặt bằng tọa độ gõ tay trên ảnh TRAIN, nên cần Fixture dời theo vật, giống ROI."""
        return False

    @property
    def shared_source_ok(self) -> bool:
        """True = hai đầu vào được lấy từ cùng một bước."""
        return False

    def used_params(self) -> tuple[str, ...]:
        """Tham số có tác dụng với cách dựng đang chọn."""
        return tuple(p.name for p in self.PARAMS)

    def check_sources(self, n: int, field: str | None) -> None:
        need = len(self.source_terminals(None))
        if n != need or field:
            raise ValueError(f"{self.name} cần {need} nguồn, nhận {n}" + (", và không dùng `field`" if field else ""))

    def _process_results(self, results, field, calib=None):
        raise ValueError(f"{self.name} là tool dựng hình, không phải Gauge")

    @abstractmethod
    def _build(self, results: list[ToolResult], T: Transform2D, size: tuple[int, int]) -> ToolResult:
        """T: phép dời ảnh train → ảnh này, chỉ dùng khi `placed`. size = (rộng, cao) của ảnh, chỉ để vẽ."""

    def run_geometry(self, results: list[ToolResult], T: Transform2D | None, size: tuple[int, int]) -> ToolResult:
        t0 = time.perf_counter()
        try:
            self.check_sources(len(results), None)
            r = self._build(results, T or Transform2D(), size)
        except ValueError as exc:                # điều kiện hình học không thỏa: câu báo viết cho người dùng, không cần tên lỗi Python
            r = ToolResult(self.name, success=False, message=str(exc))
        except Exception as exc:
            r = ToolResult(self.name, success=False, message=f"{type(exc).__name__}: {exc}")
        r.elapsed_ms = (time.perf_counter() - t0) * 1000
        return r


def draw_graphics(image: np.ndarray, graphics: list[Graphic]) -> np.ndarray:
    """Vẽ danh sách Graphic lên ảnh xám, trả về ảnh BGR (dùng làm ToolResult.overlay).

    OpenCV chỉ nhận tọa độ nguyên, nên nhân tọa độ với 2^4 và báo shift=4: vẽ được vị trí lẻ 1/16 px.
    """
    gray = image if image.dtype == np.uint8 else cv2.normalize(
        image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    shift = 4

    def fix(pt):
        return tuple(int(round(c * (1 << shift))) for c in pt)

    for g in graphics:
        bgr = g.color[::-1]
        pts = [fix(p) for p in g.points]
        if g.kind in ("polyline", "polygon") and len(pts) >= 2:
            cv2.polylines(out, [np.array(pts, np.int32)], g.kind == "polygon", bgr, 1, cv2.LINE_AA, shift)
        elif g.kind == "cross":
            r = 3 << shift
            for x, y in pts:
                cv2.line(out, (x - r, y), (x + r, y), bgr, 1, cv2.LINE_AA, shift)
                cv2.line(out, (x, y - r), (x, y + r), bgr, 1, cv2.LINE_AA, shift)
        elif g.kind == "xmark":
            r = 3 << shift
            for x, y in pts:
                cv2.line(out, (x - r, y - r), (x + r, y + r), bgr, 1, cv2.LINE_AA, shift)
                cv2.line(out, (x - r, y + r), (x + r, y - r), bgr, 1, cv2.LINE_AA, shift)
    return out
