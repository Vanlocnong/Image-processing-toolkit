"""File RAW của cảm biến + file cấu hình .json đi kèm (buổi 26).

File RAW chỉ là một dãy byte, không ghi rộng, cao, số bit hay kiểu Bayer. Đọc sai một con số thì vẫn ra "một ảnh", chỉ là ảnh rác. Vì vậy:
    - phải có file cấu hình, thiếu thì LỖI, không đoán
    - số byte tính từ cấu hình phải KHỚP ĐÚNG cỡ file, lệch một byte cũng LỖI và nói hai con số

Tìm cấu hình của anh.raw theo thứ tự: anh.json, anh.raw.json, rồi raw_config.json (một file chung cho cả thư mục).

    {"width": 640, "height": 480, "bits": 10, "pattern": "RGGB", "packing": "unpacked", "black_level": 64}

Ba mục đầu và pattern là bắt buộc. Máy khác xuất file với tên mục khác thì khai tên đó trong bảng riêng trên máy mình, xem raw_names.py.

packing   unpacked   mỗi pixel 1 byte (8 bit) hoặc 2 byte (trên 8 bit)
          mipi       nén kiểu MIPI CSI-2: RAW10 = 4 pixel trong 5 byte, RAW12 = 2 pixel trong 3 byte, RAW14 = 4 pixel trong 7 byte
align     low: 10 bit nằm ở các bit thấp (0..1023). high: nằm ở các bit cao (bội số của 64). Chỉ dùng với unpacked
shift     cách nói khác của align high: dữ liệu bị đẩy lên bao nhiêu bit. bits 10 + shift 6, hoặc bits 16 (cỡ ô chứa) + shift 6: đều là 10 bit
container uint8 / uint16: kiểu số của một pixel, chỉ để kiểm tra chéo với bits
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import numpy as np

from .raw_names import load_names, parse
from ..tools.image_convert import METHODS, PATTERNS, TO_BAYER, TO_GRAY, ImageConvertTool, bayer_to_gray, check_pattern, gray_to_bayer

RAW_EXTS = {".raw"}
SHARED_CONFIG = "raw_config.json"
MONO = "MONO"
# tên trong chương trình → những cách viết khác được chấp nhận. Không phân biệt hoa thường, dấu _ và dấu -
NAMES = {
    "width": ("width", "w", "image_width", "cols"),
    "height": ("height", "h", "image_height", "rows"),
    "bits": ("bits", "bit_depth", "bits_per_pixel", "bpp", "raw_bits"),
    "pattern": ("pattern", "bayer", "bayer_pattern", "bayer_order", "cfa", "cfa_pattern", "pixel_format", "color_order"),
    "packing": ("packing", "pack", "raw_type"),
    "align": ("align", "alignment"),
    "endian": ("endian", "endianness", "byte_order"),
    "offset": ("offset", "header_size", "header_bytes"),
    "tail": ("tail", "footer_size", "footer_bytes"),
    "shift": ("shift",),
    "container": ("container", "dtype"),
    "stride": ("stride", "bytes_per_line", "line_stride"),
    "black_level": ("black_level", "blc", "pedestal"),
    "gain_r": ("gain_r", "r_gain", "wb_r"),
    "gain_b": ("gain_b", "b_gain", "wb_b"),
    "method": ("method", "demosaic"),
    "gray_bits": ("gray_bits", "output_bits"),
}
_MIPI = {10: (4, 5), 12: (2, 3), 14: (4, 7)}              # bit → (số pixel, số byte) của một nhóm


def _key(name: str) -> str:
    return str(name).lower().replace("_", "").replace("-", "").replace(" ", "")


_LOOKUP = {_key(alias): name for name, aliases in NAMES.items() for alias in aliases}


@dataclass(frozen=True)
class RawConfig:
    width: int
    height: int
    bits: int
    pattern: str                      # RGGB, BGGR, GBRG, GRBG hoặc MONO (cảm biến đen trắng)
    packing: str = "unpacked"
    align: str = "low"
    endian: str = "little"
    offset: int = 0                   # số byte đầu file phải bỏ qua
    tail: int = 0                     # số byte cuối file phải bỏ qua
    stride: int = 0                   # số byte mỗi hàng, 0 = vừa khít
    black_level: float = 0.0
    gain_r: float = 1.0
    gain_b: float = 1.0
    method: str = "edge_aware"
    gray_bits: int = 8
    unused: tuple[str, ...] = ()      # mục trong file mà chương trình không hiểu: nói ra, vì có thể là gõ nhầm tên
    note: str = ""                    # điều lạ thấy được khi đọc dữ liệu

    def __post_init__(self):
        for name in ("width", "height", "bits", "offset", "tail", "stride", "gray_bits"):
            object.__setattr__(self, name, _integer(name, getattr(self, name)))
        object.__setattr__(self, "pattern", str(self.pattern).upper())
        for name in ("packing", "align", "endian", "method"):
            object.__setattr__(self, name, str(getattr(self, name)).lower())
        if self.width < 4 or self.height < 4:
            raise ValueError(f"width và height phải từ 4 trở lên, nhận {self.width} × {self.height}")
        if self.pattern != MONO:
            check_pattern(self.pattern)
            if self.width % 2 or self.height % 2:
                raise ValueError(f"Ảnh Bayer phải có số hàng, số cột chẵn, nhận {self.width} × {self.height}")
        for name, allowed in (("packing", ("unpacked", "mipi")), ("align", ("low", "high")), ("endian", ("little", "big")),
                              ("method", METHODS), ("gray_bits", (8, 16))):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} = {getattr(self, name)!r} không có. Chọn: {', '.join(map(str, allowed))}")
        if not 8 <= self.bits <= 16:
            raise ValueError(f"bits phải từ 8 tới 16, nhận {self.bits}")
        if self.packing == "mipi" and self.bits not in _MIPI:
            raise ValueError(f"packing mipi chỉ có với 10, 12 hoặc 14 bit, nhận {self.bits}")
        if self.packing == "mipi" and self.width % _MIPI[self.bits][0]:
            raise ValueError(f"RAW{self.bits} nén MIPI cần width chia hết cho {_MIPI[self.bits][0]}, nhận {self.width}")
        if self.offset < 0 or self.tail < 0 or (self.stride and self.stride < self.row_bytes):
            raise ValueError(f"offset, tail phải ≥ 0 và stride phải ≥ {self.row_bytes} byte, nhận {self.offset}, {self.tail} và {self.stride}")
        self.tool()                                       # mức đen và cân bằng trắng: cùng một luật với ImageConvert

    @property
    def row_bytes(self) -> int:
        """Số byte có dữ liệu trong một hàng."""
        if self.packing == "mipi":
            px, size = _MIPI[self.bits]
            return self.width // px * size
        return self.width * self.pixel_bytes

    @property
    def pixel_bytes(self) -> int:
        return 1 if self.bits == 8 else 2

    @property
    def file_bytes(self) -> int:
        return self.offset + self.height * (self.stride or self.row_bytes) + self.tail

    def tool(self, direction: str = TO_GRAY) -> ImageConvertTool:
        """ImageConvert với đúng các số trong cấu hình."""
        try:
            return ImageConvertTool(direction=direction, pattern=self.pattern if self.pattern in PATTERNS else PATTERNS[0], method=self.method,
                                    bits=self.bits, black_level=self.black_level, gain_r=self.gain_r, gain_b=self.gain_b, gray_bits=self.gray_bits)
        except ValueError as exc:
            raise ValueError(f"Cấu hình RAW: {exc}") from None

    def to_dict(self) -> dict:
        """Nội dung file .json. Có bảng tên riêng thì ghi theo tên đó; mục nào bảng không có mà khác mặc định thì ghi thêm bằng tên của chương trình."""
        own = {k: v for k, v in asdict(self).items() if k not in ("unused", "note")}
        user = load_names(set(NAMES))
        if not user.names:
            return own
        out, left, targets = {}, dict(own), set(x for x in user.names.values() if isinstance(x, str))
        if "shift" in targets and self.packing == "unpacked":
            high = self.align == "high"
            own |= {"shift": 16 - self.bits if high else 0, "bits": 16 if high else self.bits}
            left.pop("align")
        own.setdefault("shift", 0)
        own["container"] = "uint8" if self.pixel_bytes == 1 else "uint16"
        for name, to in user.names.items():
            if isinstance(to, str):
                v = own[to]
                out[name] = next((theirs for theirs, ours in user.values.get(to, {}).items() if ours == v), v)
                left.pop(to, None)
            else:
                v = next(iter(to.values()))
                out[name] = [_filled(x, own) for x in v] if isinstance(v, list) else _filled(v, own)
        default = {f.name: f.default for f in fields(RawConfig)}
        out |= {k: v for k, v in left.items() if v != default[k]}
        return {user.group: out} if user.group else out

    @staticmethod
    def from_dict(d: dict) -> "RawConfig":
        if not isinstance(d, dict):
            raise ValueError("File cấu hình RAW phải là một nhóm {...}")
        if len(d) == 1 and isinstance(next(iter(d.values())), dict):        # mọi mục nằm trong một nhóm có tên
            d = next(iter(d.values()))
        user = load_names(set(NAMES))
        theirs = {_key(k): v for k, v in user.names.items()}
        got, source, unused = {}, {}, []
        for k, v in d.items():
            name = theirs.get(_key(k), _LOOKUP.get(_key(k)))
            if isinstance(name, dict):
                if "phai_la" in name and v != name["phai_la"]:
                    raise ValueError(f"{k} = {v!r}: chương trình chưa làm việc này, chỉ đọc được file có {k} = {name['phai_la']!r}")
                continue
            if name is None:
                unused.append(str(k))
                continue
            values = {_key(a): b for a, b in user.values.get(name, {}).items()}
            v = values.get(_key(v), v) if isinstance(v, str) else v
            if name in got and got[name] != v:
                raise ValueError(f"Hai mục {source[name]!r} và {k!r} cùng nói về {name} nhưng khác nhau: {got[name]!r} và {v!r}")
            got[name], source[name] = v, k
        missing = [f.name for f in fields(RawConfig)[:4] if f.name not in got]
        if missing:
            raise ValueError("Cấu hình RAW thiếu " + "; ".join(f"{m} (hoặc {', '.join(NAMES[m][1:])})" for m in missing)
                             + f". File có các mục: {', '.join(map(str, d)) or 'không có gì'}")
        shift, container = _integer("shift", got.pop("shift", 0)), got.pop("container", None)
        if shift:
            bits = _integer("bits", got["bits"])
            if shift < 0 or got.get("packing", "unpacked") != "unpacked" or 16 not in (bits, bits + shift):
                raise ValueError(f"shift = {shift} không khớp với bits = {bits}. Với pixel 16 bit: bits + shift = 16, hoặc bits = 16")
            got |= {"bits": bits - shift if bits == 16 else bits, "align": "high"}
        c = RawConfig(**got, unused=tuple(unused))
        want = "uint8" if c.pixel_bytes == 1 else "uint16"
        if container is not None and c.packing == "unpacked" and str(container).lower() != want:
            raise ValueError(f"{source['container']} = {container!r} không khớp với {c.bits} bit, phải là {want}")
        return c

    def describe(self) -> str:
        packed = "nén MIPI" if self.packing == "mipi" else f"{self.pixel_bytes} byte mỗi pixel"
        return f"{self.width}×{self.height}, {self.bits} bit, {self.pattern}, {packed}"


def _filled(v, own: dict):
    """"$width" → số thật của width."""
    return own.get(v[1:], v) if isinstance(v, str) and v.startswith("$") else v


def _integer(name: str, v) -> int:
    try:
        if isinstance(v, bool) or float(v) != int(float(v)):
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} phải là số nguyên, nhận {v!r}") from None
    return int(float(v))


def is_raw(path) -> bool:
    return path is not None and Path(path).suffix.lower() in RAW_EXTS


def config_places(path) -> list[Path]:
    p = Path(path)
    return [p.with_suffix(".json"), p.with_name(p.name + ".json"), p.with_name(SHARED_CONFIG)]


def find_config(path) -> Path:
    places = config_places(path)
    for p in places:
        if p.is_file():
            return p
    raise ValueError(f"{Path(path).name} không có file cấu hình đi kèm. Đặt một trong các file này cạnh nó: {', '.join(p.name for p in places)}")


def load_config(path) -> RawConfig:
    path = Path(path)
    try:
        return RawConfig.from_dict(parse(path.read_text(encoding="utf-8-sig")))
    except (ValueError, TypeError) as exc:                # JSONDecodeError và UnicodeDecodeError là ValueError
        raise ValueError(f"{path.name}: {exc}") from None


def unpack(data: bytes, c: RawConfig) -> np.ndarray:
    """Dãy byte → ảnh một kênh, dữ liệu ở các bit thấp (uint8 nếu 8 bit, còn lại uint16)."""
    if len(data) != c.file_bytes:
        raise ValueError(f"file có {len(data)} byte, cấu hình ({c.describe()}) cần đúng {c.file_bytes} byte. "
                         "Kiểm tra width, height, bits, packing, offset, tail, stride")
    rows = np.frombuffer(data, np.uint8, count=c.file_bytes - c.offset - c.tail, offset=c.offset).reshape(c.height, c.stride or c.row_bytes)[:, :c.row_bytes]
    if c.packing == "mipi":
        px, size = _MIPI[c.bits]
        g = rows.reshape(c.height, -1, size).astype(np.uint16)
        low_bits = c.bits - 8                             # các byte đầu giữ 8 bit cao của từng pixel, các byte cuối gom những bit thấp
        tail = sum(g[:, :, px + i].astype(np.uint32) << (8 * i) for i in range(size - px))
        low = np.stack([(tail >> (low_bits * i)) & ((1 << low_bits) - 1) for i in range(px)], axis=2)
        return ((g[:, :, :px] << low_bits) | low.astype(np.uint16)).reshape(c.height, c.width)
    if c.pixel_bytes == 1:
        return rows.copy()
    img = np.ascontiguousarray(rows).view("<u2" if c.endian == "little" else ">u2").astype(np.uint16)
    if c.align == "high":
        img >>= 16 - c.bits
    return img


def pack(image: np.ndarray, c: RawConfig) -> bytes:
    """Ngược với unpack. offset, tail và phần đệm cuối hàng ghi số 0."""
    if image.shape != (c.height, c.width):
        raise ValueError(f"Ảnh {image.shape[1]}×{image.shape[0]} khác cỡ trong cấu hình {c.width}×{c.height}")
    if int(image.max()) >= 1 << c.bits:
        raise ValueError(f"Ảnh có mức {int(image.max())}, không vừa {c.bits} bit")
    if c.packing == "mipi":
        px, size = _MIPI[c.bits]
        low_bits = c.bits - 8
        g = image.astype(np.uint32).reshape(c.height, -1, px)
        tail = sum((g[:, :, i] & ((1 << low_bits) - 1)) << (low_bits * i) for i in range(px))
        rows = np.concatenate([g >> low_bits, np.stack([(tail >> (8 * i)) & 255 for i in range(size - px)], axis=2)], axis=2)
        rows = rows.astype(np.uint8).reshape(c.height, c.row_bytes)
    elif c.pixel_bytes == 1:
        rows = image.astype(np.uint8)
    else:
        v = image.astype(np.uint16) << (16 - c.bits if c.align == "high" else 0)
        rows = np.ascontiguousarray(v.astype("<u2" if c.endian == "little" else ">u2")).view(np.uint8).reshape(c.height, c.row_bytes)
    out = np.zeros((c.height, c.stride or c.row_bytes), np.uint8)
    out[:, :c.row_bytes] = rows
    return bytes(c.offset) + out.tobytes() + bytes(c.tail)


def _low_bits_used(data: bytes, c: RawConfig) -> bool:
    return bool((unpack(data, replace(c, bits=16)) & ((1 << (16 - c.bits)) - 1)).any())


def load_raw(path, config: RawConfig | None = None) -> tuple[np.ndarray, RawConfig]:
    """(ảnh một kênh CHƯA đổi sang xám, cấu hình). config = None: lấy file .json đi kèm."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file ảnh: {path}")
    c = config or load_config(find_config(path))
    try:
        data = path.read_bytes()
        image = unpack(data, c)
        if c.align == "high" and c.packing == "unpacked" and 8 < c.bits < 16 and _low_bits_used(data, c):
            c = replace(c, note=f"{16 - c.bits} bit thấp có dữ liệu nhưng cấu hình bảo bỏ đi: kiểm tra lại số bit")
        return image, c
    except ValueError as exc:
        raise ValueError(f"{path.name}: {exc}") from None


def to_gray(image: np.ndarray, c: RawConfig) -> np.ndarray:
    return bayer_to_gray(image, None if c.pattern == MONO else c.pattern, method=c.method, bits=c.bits, black_level=c.black_level,
                         gain_r=c.gain_r, gain_b=c.gain_b, gray_bits=c.gray_bits)[0]


def load_raw_gray(path) -> np.ndarray:
    image, c = load_raw(path)
    try:
        return to_gray(image, c)
    except ValueError as exc:
        raise ValueError(f"{Path(path).name}: {exc}") from None


def save_raw(path, image: np.ndarray, config: RawConfig) -> tuple[Path, Path]:
    """Ghi ảnh Bayer ra anh.raw + anh.json. Trả về hai đường dẫn."""
    path = Path(path)
    data = pack(image, config)
    side = path.with_suffix(".json")
    if side.exists():                                     # vd. một file job cùng tên: không được ghi đè lên
        try:
            load_config(side)
        except (OSError, ValueError):
            raise ValueError(f"{side.name} đã có và không phải cấu hình RAW. Đặt tên khác cho file RAW") from None
    path.write_bytes(data)
    side.write_text(json.dumps(config.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return path, side


def save_gray_as_raw(path, gray: np.ndarray, config: RawConfig) -> tuple[Path, Path]:
    bayer, _ = gray_to_bayer(gray, None if config.pattern == MONO else config.pattern, bits=config.bits, black_level=config.black_level,
                             gain_r=config.gain_r, gain_b=config.gain_b)
    return save_raw(path, bayer, config)


__all__ = ["MONO", "NAMES", "RAW_EXTS", "RawConfig", "TO_BAYER", "config_places", "find_config", "is_raw", "load_config", "load_raw",
           "load_raw_gray", "pack", "save_gray_as_raw", "save_raw", "to_gray", "unpack"]
