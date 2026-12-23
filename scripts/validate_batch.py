"""Buổi 15 — chạy hàng loạt có đáng tin không? Tạo một lô ảnh giả lập đã biết trước đáp án rồi hỏi bốn câu:

1. ĐÚNG:      kết luận từng ảnh có khớp với lỗi đã cố ý tạo ra không?
2. LẶP LẠI:   chạy lô hai lần (một lần từ dòng lệnh, một lần trong tiến trình này), số trong CSV có y hệt không?
3. KHÔNG PHỤ THUỘC THỨ TỰ: đo từng ảnh theo thứ tự ngược, có ra đúng số trong CSV không? (Pipeline không "nhớ" ảnh trước)
4. RAM:       có tăng dần theo số ảnh không? (chỉ đo được trên Linux)

Chạy:  python scripts/validate_batch.py          (khoảng 1 phút; ảnh và kết quả ra output/validate/buoi15_lo)
"""
from __future__ import annotations

import csv
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.synthetic import make_plate                                                      # noqa: E402
from vision_toolkit.core import run_batch                                                   # noqa: E402
from vision_toolkit.core.pipeline import DAT, KHONG_DAT, LOI                                # noqa: E402
from vision_toolkit.io.image_source import FolderSource, load_gray                          # noqa: E402
from vision_toolkit.io.pipeline_file import load_pipeline                                   # noqa: E402
from vision_toolkit.io.result_logger import ResultLogger                                    # noqa: E402

OUT = ROOT / "output" / "validate" / "buoi15_lo"
JOB = ROOT / "vision_toolkit" / "jobs" / "buoi12_do_luong.json"
# (loại, tham số vẽ, kết luận đúng). Mức lỗi cách giới hạn dung sai ≥ 0.05 px để đáp án không mập mờ.
KINDS = [("tot", {}, DAT), ("ranh_24.05", {"slot_width": 24.05}, DAT), ("ranh_24.2", {"slot_width": 24.2}, KHONG_DAT),
         ("ranh_23.8", {"slot_width": 23.8}, KHONG_DAT), ("lo_nho", {"hole_r": 21.5}, KHONG_DAT),
         ("mat_F", {"mark": False}, LOI)]
N_EACH = 6


def render(task):
    path, pose, kw, seed = task
    cv2.setNumThreads(1)
    cv2.imencode(".png", make_plate(pose, seed=seed, **kw))[1].tofile(str(path))


def rss_mb() -> float | None:
    try:
        return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e6
    except (OSError, ValueError, AttributeError):
        return None


def table(folder: Path) -> list[dict]:
    with open(folder / "ket_qua.csv", encoding="utf-8-sig", newline="") as f:
        return [{k: v for k, v in r.items() if k not in ("thoi_gian", "ms")} for r in csv.DictReader(f)]


def main() -> int:
    if OUT.exists():
        shutil.rmtree(OUT)                    # thư mục do chính script này tạo ra
    images = OUT / "anh"
    images.mkdir(parents=True)
    rng = np.random.default_rng(15)
    truth, tasks = {}, []
    for i in range(N_EACH * len(KINDS)):
        kind, kw, verdict = KINDS[i % len(KINDS)]
        name = f"{i + 1}_{kind}.png"
        truth[name] = verdict
        pose = (320 + rng.uniform(-40, 40), 240 + rng.uniform(-12, 12), rng.uniform(-180, 180))
        tasks.append((images / name, pose, kw, 500 + i))
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
        list(ex.map(render, tasks))
    (images / "99_hong.png").write_bytes(b"file hong")
    truth["99_hong.png"] = LOI

    t0 = time.perf_counter()
    cli = subprocess.Popen([sys.executable, "-m", "vision_toolkit.run_folder", str(JOB), str(images), "--out",
                            str(OUT / "dong_lenh"), "--overlay", "khong"], cwd=ROOT, stdout=subprocess.DEVNULL)
    pipe, _ = load_pipeline(JOB)
    ram = []
    with ResultLogger(OUT / "trong_tien_trinh", pipe) as log:
        summary = run_batch(pipe, FolderSource(images), lambda it, im: (log.add(it, im), ram.append(rss_mb())))
    code = cli.wait()
    a = table(OUT / "trong_tien_trinh")
    b = table(next((OUT / "dong_lenh").iterdir()))
    print(f"{summary.text()}; hai lần chạy song song hết {time.perf_counter() - t0:.0f} s")

    wrong = [(r["anh"], r["ket_luan"], truth[r["anh"]]) for r in a if r["ket_luan"] != truth[r["anh"]]]
    print(f"1. Kết luận đúng: {len(a) - len(wrong)}/{len(truth)} ảnh", *wrong)
    print(f"2. Hai lần chạy cho CSV {'Y HỆT' if a == b else 'KHÁC NHAU'} (mã thoát dòng lệnh {code}, đúng phải là 1)")
    names = [n for n in pipe.names() if n.startswith("g_")]
    worst, compared = 0.0, 0
    for r in reversed(a):
        if r["ket_luan"] == LOI:
            continue
        res = pipe.run(load_gray(images / r["anh"]))
        for n in names:
            worst, compared = max(worst, abs(res[n]["measured"] - float(r[n]))), compared + 1
    print(f"3. Đo lại ngược thứ tự: {compared} số, lệch lớn nhất {worst:.1e} px (CSV làm tròn tới 5e-7)")
    if ram[0] is not None:
        print(f"4. RAM sau ảnh 5: {ram[4]:.0f} MB, sau ảnh {len(ram)}: {ram[-1]:.0f} MB")
    return 0 if not wrong and len(a) == len(truth) and a == b and code == 1 and worst < 5.1e-7 else 1


if __name__ == "__main__":
    sys.exit(main())
