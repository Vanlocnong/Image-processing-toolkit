"""So hai báo cáo --self-test: số đo của bản .exe có giống bản mã nguồn không.

    python dong_goi/compare_self_test.py nguon.json exe.json
"""
import json
import math
import sys

TOL = 1e-9      # cùng thư viện, cùng máy ⇒ phải trùng; 1e-9 chỉ để bỏ qua làm tròn


def compare(a: dict, b: dict, tol: float = TOL) -> list[str]:
    """Danh sách khác biệt (rỗng = giống nhau). Thiếu số đo cũng là khác biệt."""
    if not a or not b:
        return ["báo cáo không có số đo nào"]
    diff = [f"chỉ có ở một bên: {k}" for k in sorted(a.keys() ^ b.keys())]
    for k in sorted(a.keys() & b.keys()):
        if not (math.isclose(a[k], b[k], rel_tol=0, abs_tol=tol) or (math.isnan(a[k]) and math.isnan(b[k]))):
            diff.append(f"{k}: {a[k]!r} khác {b[k]!r}")
    return diff


def main(p1: str, p2: str) -> int:
    r1, r2 = (json.load(open(p, encoding="utf-8")) for p in (p1, p2))
    diff = compare(r1["numbers"], r2["numbers"])
    print(f"So {len(r1['numbers'])} số: " + ("giống hệt" if not diff else f"{len(diff)} chỗ khác"))
    print("\n".join(diff[:20]))
    return 1 if diff else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main(*sys.argv[1:3]))
