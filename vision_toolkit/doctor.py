"""Công cụ "bác sĩ": in ra môi trường đang chạy Vision Toolkit để tìm lỗi cài đặt / import.

Chạy:  python -m vision_toolkit

Trả lời các câu hỏi hay gặp khi "trên máy mình chạy, máy kia không chạy":
  - Đang dùng Python nào (đường dẫn file python.exe)? venv đã bật chưa?
  - vision_toolkit được nạp từ thư mục nào? Cài kiểu editable (pip install -e) hay bản copy?
  - Phiên bản numpy / OpenCV / PySide6 / matplotlib.
  - Module nào bị "che khuất" (một file tự đặt tên cv2.py, numpy.py ... nằm trước bản thật trong sys.path)?
  - Thư mục dự án đang ở nhánh git nào, commit nào, có sửa đổi chưa commit không?

Mọi hàm chỉ ĐỌC thông tin, không sửa gì.
"""
from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Thư viện vision_toolkit dùng. (tên import, tên gói trên pip, bắt buộc?)
DEPENDENCIES = [
    ("numpy", "numpy", True),
    ("cv2", "opencv-python-headless", True),
    ("zxingcpp", "zxing-cpp", True),
    ("PySide6", "PySide6-Essentials", False),
    ("matplotlib", "matplotlib", False),
    ("pytest", "pytest", False),
]


@dataclass
class ModuleInfo:
    name: str
    found: bool
    version: str | None = None
    origin: str | None = None          # file được nạp (…/__init__.py hoặc .pyd/.so)
    shadowed: bool = False             # True nếu nạp từ NGOÀI site-packages / thư viện chuẩn
    required: bool = True


@dataclass
class GitInfo:
    available: bool
    branch: str | None = None
    commit: str | None = None
    dirty_files: int = 0


@dataclass
class Report:
    python_version: str
    executable: str
    in_venv: bool
    prefix: str
    package_dir: str
    editable: bool
    sys_path: list[str]
    modules: list[ModuleInfo] = field(default_factory=list)
    git: GitInfo | None = None
    warnings: list[str] = field(default_factory=list)


def in_venv() -> bool:
    """venv bật khi sys.prefix (thư mục của môi trường đang chạy) khác sys.base_prefix (Python gốc)."""
    return sys.prefix != sys.base_prefix


def _install_dirs() -> list[Path]:
    """Các thư mục "chính thống": site-packages của môi trường + thư viện chuẩn của Python gốc."""
    import site
    import sysconfig
    dirs = [Path(p) for p in site.getsitepackages()]
    if site.ENABLE_USER_SITE and site.getusersitepackages():
        dirs.append(Path(site.getusersitepackages()))
    for key in ("stdlib", "platstdlib", "purelib", "platlib"):
        dirs.append(Path(sysconfig.get_paths()[key]))
    return [d.resolve() for d in dirs]


def _is_under(path: Path, parents: list[Path]) -> bool:
    return any(path == p or p in path.parents for p in parents)


def inspect_module(name: str, dist: str | None = None, required: bool = True) -> ModuleInfo:
    """Tìm module `name` giống hệt cách `import` sẽ tìm, nhưng KHÔNG chạy nó (find_spec chỉ tìm, không nạp)."""
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        spec = None
    if spec is None:
        return ModuleInfo(name, False, required=required)
    origin = spec.origin if spec.origin not in (None, "built-in", "frozen") else None
    shadowed = origin is not None and not _is_under(Path(origin).resolve(), _install_dirs())
    version = None
    try:
        version = importlib.metadata.version(dist or name)
    except importlib.metadata.PackageNotFoundError:
        pass
    return ModuleInfo(name, True, version, origin, shadowed, required)


def git_info(repo: Path) -> GitInfo:
    """Hỏi git (nếu có cài) đang ở nhánh / commit nào. Không có git hoặc không phải repo ⇒ available=False."""
    def run(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True,
                              timeout=10).stdout.strip()
    try:
        branch = run("rev-parse", "--abbrev-ref", "HEAD")
        commit = run("log", "-1", "--format=%h %s")
        status = run("status", "--porcelain")
    except (OSError, subprocess.SubprocessError):
        return GitInfo(False)
    return GitInfo(True, branch, commit, len([ln for ln in status.splitlines() if ln.strip()]))


def collect() -> Report:
    import vision_toolkit
    pkg_dir = Path(vision_toolkit.__file__).resolve().parent
    # Cài editable: package nằm ở thư mục dự án, NGOÀI site-packages (site-packages chỉ có 1 file "chỉ đường").
    editable = not _is_under(pkg_dir, _install_dirs())
    rep = Report(
        python_version=sys.version.split()[0],
        executable=sys.executable,
        in_venv=in_venv(),
        prefix=sys.prefix,
        package_dir=str(pkg_dir),
        editable=editable,
        sys_path=list(sys.path),
    )
    rep.modules = [inspect_module(n, d, r) for n, d, r in DEPENDENCIES]
    repo = pkg_dir.parent
    rep.git = git_info(repo) if (repo / ".git").exists() else None

    if not rep.in_venv:
        rep.warnings.append("venv CHƯA bật: lệnh 'python' đang là Python hệ thống. "
                            "Chạy .\\.venv\\Scripts\\Activate.ps1 trước.")
    for m in rep.modules:
        if not m.found and m.required:
            rep.warnings.append(f"Thiếu {m.name}: pip install -e \".[dev,gui]\" (trong venv).")
        if m.shadowed:
            rep.warnings.append(f"{m.name} bị CHE KHUẤT: đang nạp {m.origin} thay vì bản cài trong site-packages. "
                                f"Đổi tên file đó.")
    cwd = Path.cwd()
    da_bao = {m.name for m in rep.modules if m.shadowed}
    for n, _, _ in DEPENDENCIES:
        if n not in da_bao and ((cwd / f"{n}.py").exists() or (cwd / n / "__init__.py").exists()):
            rep.warnings.append(f"Thư mục hiện tại có {n}.py / {n}\\ : 'python -m ...' chạy từ đây sẽ nạp nhầm nó.")
    if rep.git and rep.git.available and rep.git.dirty_files:
        rep.warnings.append(f"Git: {rep.git.dirty_files} file thay đổi chưa commit "
                            "(git pull có thể bị từ chối nếu đụng cùng file).")
    return rep


def format_report(rep: Report) -> str:
    ok = lambda b: "có" if b else "KHÔNG"   # noqa: E731
    lines = [
        "== Vision Toolkit: kiểm tra môi trường ==",
        f"Python        : {rep.python_version}",
        f"python.exe    : {rep.executable}",
        f"venv đang bật : {ok(rep.in_venv)}   (sys.prefix = {rep.prefix})",
        f"vision_toolkit: {rep.package_dir}",
        f"cài editable  : {ok(rep.editable)}   (có ⇒ sửa code là chạy ngay, không cần cài lại)",
        "",
        "Thư viện:",
    ]
    for m in rep.modules:
        if not m.found:
            lines.append(f"  {m.name:<11} {'THIẾU' if m.required else '(không cài, tùy chọn)'}")
        else:
            flag = "   <== CHE KHUẤT" if m.shadowed else ""
            lines.append(f"  {m.name:<11} {m.version or '?':<10} {m.origin or ''}{flag}")
    lines += ["", "sys.path (import tìm theo thứ tự này, gặp đâu lấy đó):"]
    lines += [f"  [{i}] {p if p else '(thư mục hiện tại)'}" for i, p in enumerate(rep.sys_path)]
    lines.append("")
    if rep.git is None:
        lines.append("Git: thư mục cài không phải repo git (cài thường, không editable?)")
    elif not rep.git.available:
        lines.append("Git: không chạy được lệnh git (chưa cài hoặc không có trong PATH)")
    else:
        lines.append(f"Git: nhánh {rep.git.branch}   commit {rep.git.commit}   "
                     f"file chưa commit: {rep.git.dirty_files}")
    lines.append("")
    if rep.warnings:
        lines.append("CẢNH BÁO:")
        lines += [f"  - {w}" for w in rep.warnings]
    else:
        lines.append("Không có cảnh báo.")
    return "\n".join(lines)


def main() -> int:
    print(format_report(collect()))
    return 0
