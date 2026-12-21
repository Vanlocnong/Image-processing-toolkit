"""Buổi 11: Fixture (T = pose_now @ pose_train⁻¹) và Pipeline (chạy tuần tự, bước sau dùng kết quả bước trước).

Ground truth: tấm chi tiết tổng hợp (tests/synthetic.make_plate) vẽ ở tư thế biết trước ⇒ biết chính xác
tâm lỗ, bề rộng rãnh, góc cạnh ở mọi ảnh.
"""
import json
import math

import numpy as np
import pytest

from tests.synthetic import PLATE, make_plate, plate_pipeline, plate_to_image
from vision_toolkit.core import (AnnulusROI, Fixture, FixtureError, Pipeline, RectROI, RotatedRectROI, ToolResult,
                                 Transform2D, pose_from_points, pose_from_result)
from vision_toolkit.core.fixture import offset_from_train
from vision_toolkit.core.pipeline import axis_graphics, roi_outline
from vision_toolkit.io.pipeline_file import load_pipeline, save_pipeline
from vision_toolkit.tools import BlobTool, CaliperTool, CircleFinderTool, HistogramTool

TRAIN_POSE = (320.0, 240.0, 0.0)


@pytest.fixture(scope="module")
def train_img():
    return make_plate(TRAIN_POSE, seed=1)


@pytest.fixture(scope="module")
def pipe(train_img):
    return plate_pipeline(train_img, TRAIN_POSE)


def hole_gt(pose, k):
    return plate_to_image(pose, *PLATE["holes"][k])


# --- Fixture: toán ----------------------------------------------------------------------------------

def test_pose_from_points_angle_convention():
    # y ảnh hướng xuống: điểm 2 nằm DƯỚI-phải điểm 1 ⇒ góc dương (cùng chiều kim đồng hồ), như Transform2D
    p = pose_from_points((10, 10), (20, 20))
    assert (p.tx, p.ty) == (10, 10)
    assert p.angle_deg == pytest.approx(45)
    assert pose_from_points((0, 0), (-5, 0)).angle_deg == pytest.approx(180)
    with pytest.raises(FixtureError):
        pose_from_points((3, 3), (3.2, 3.1))


def test_fixture_transform_identity_and_point_follows_object():
    rng = np.random.default_rng(11)
    for _ in range(20):
        train = Transform2D(*rng.uniform(50, 400, 2), rng.uniform(-180, 180))
        now = Transform2D(*rng.uniform(50, 400, 2), rng.uniform(-180, 180))
        fx = Fixture(train)
        I = fx.transform(train)
        assert (I.tx, I.ty, I.angle_deg % 360) == pytest.approx((0, 0, 0), abs=1e-9)
        # một điểm cố định trên vật, tọa độ (u, v) trong hệ vật
        u, v = rng.uniform(-100, 100, 2)
        p_train = train.apply(u, v)
        p_now = now.apply(u, v)
        T = fx.transform(now)
        assert T.apply(*p_train) == pytest.approx(p_now, abs=1e-9)
        assert T.inverse().apply(*p_now) == pytest.approx(p_train, abs=1e-9)


def test_untrained_fixture_raises():
    with pytest.raises(FixtureError):
        Fixture().transform(Transform2D())


def test_offset_from_train_is_measured_at_the_landmark_not_image_origin():
    train = Transform2D(300, 200, 0)
    now = Transform2D(302, 201, 10)            # điểm mốc chỉ dời (2, 1), xoay 10°
    T = Fixture(train).transform(now)
    assert math.hypot(T.tx, T.ty) > 30          # gốc ảnh bị "dời" rất xa vì xoay quanh điểm mốc
    assert offset_from_train(T, train) == pytest.approx((2, 1, 10), abs=1e-9)
    T2 = Fixture(Transform2D(0, 0, 170)).transform(Transform2D(0, 0, -170))
    assert offset_from_train(T2, Transform2D(0, 0, 170))[2] == pytest.approx(20)   # quấn về (−180, 180]


def test_pose_from_result_requires_a_locating_tool():
    with pytest.raises(FixtureError, match="không cho vị trí"):
        pose_from_result(ToolResult("Histogram"))
    with pytest.raises(FixtureError, match="chạy lỗi"):
        pose_from_result(ToolResult("X", success=False, message="hỏng"))
    assert pose_from_result(ToolResult("X", pose=Transform2D(1, 2, 3))) == Transform2D(1, 2, 3)


def test_tools_report_pose(train_img):
    r = CircleFinderTool(polarity="dark_to_light").run(train_img, AnnulusROI(200, 300, 12, 34))
    assert (r.pose.tx, r.pose.ty, r.pose.angle_deg) == pytest.approx((200, 300, 0), abs=0.05)
    b = BlobTool(polarity="dark", threshold_mode="fixed", threshold=100).run(train_img, RectROI(170, 270, 60, 60))
    assert (b.pose.tx, b.pose.ty) == pytest.approx((200, 300), abs=0.1)
    assert HistogramTool().run(train_img).pose is None
    d = r.to_dict()
    assert d["pose"]["tx"] == pytest.approx(200, abs=0.05)


# --- Pipeline: dựng + kiểm tra ----------------------------------------------------------------------

def test_pipeline_rejects_bad_structure():
    p = Pipeline("x").add_tool("a", CircleFinderTool(), AnnulusROI(10, 10, 2, 5))
    with pytest.raises(ValueError, match="trùng"):
        p.add_tool("a", CaliperTool(), RectROI(0, 0, 5, 5))
    with pytest.raises(ValueError, match="Chưa có bước"):
        p.add_tool("b", CaliperTool(), RectROI(0, 0, 5, 5), fixture="fx")      # fixture phải ở PHÍA TRÊN
    with pytest.raises(ValueError, match="không phải bước Fixture"):
        p.add_tool("b", CaliperTool(), RectROI(0, 0, 5, 5), fixture="a")
    with pytest.raises(ValueError, match="1 hoặc 2"):
        p.add_fixture("fx", "a", "a", "a")
    p.add_fixture("fx", "a")
    with pytest.raises(ValueError, match="không phải một bước Tool"):
        p.add_fixture("fx2", "fx")
    with pytest.raises(TypeError):                                             # Caliper không nhận vành khuyên
        p.add_tool("c", CaliperTool(), AnnulusROI(10, 10, 2, 5), fixture="fx")
    with pytest.raises(ValueError, match="cần ROI"):
        p.add_tool("d", HistogramTool(), None, fixture="fx")
    assert p.names() == ["a", "fx"]


def test_run_before_train_raises():
    p = Pipeline().add_tool("a", CircleFinderTool(), AnnulusROI(10, 10, 2, 5)).add_fixture("fx", "a")
    with pytest.raises(FixtureError, match="chưa train"):
        p.run(np.zeros((50, 50), np.uint8))


def test_failed_train_keeps_old_train_pose(pipe, train_img):
    old = pipe.step("fx_mau").fixture.train_pose
    with pytest.raises(FixtureError):
        pipe.train(np.full_like(train_img, 128))            # ảnh trơn: không tìm thấy dấu F
    assert pipe.step("fx_mau").fixture.train_pose == old
    assert pipe.trained


def test_train_image_gives_identity(pipe, train_img):
    res = pipe.run(train_img)
    assert res.passed
    for fx in ("fx_mau", "fx_2lo"):
        v = res[fx].values
        assert (v["dx"], v["dy"], v["dangle_deg"]) == pytest.approx((0, 0, 0), abs=1e-9)


# --- Pipeline: đo trên ảnh vật lệch -----------------------------------------------------------------

POSES = [(346.3, 221.7, 0.0), (311.8, 252.4, 6.5), (333.1, 236.9, -17.3), (318.6, 243.2, 38.0),
         (324.4, 238.1, 176.0), (300.5, 248.8, -41.2)]


@pytest.mark.parametrize("pose", POSES)
def test_pipeline_follows_moved_plate(pipe, pose):
    res = pipe.run(make_plate(pose, seed=7))
    assert res.success and res.passed, {n: s.result.message for n, s in res.steps.items()}
    # Fixture tinh (2 lỗ) cho đúng độ dời của tấm (tính tại lỗ trái) và góc
    fx = res["fx_2lo"].values
    gx, gy = hole_gt(pose, 0)
    tx, ty = hole_gt(TRAIN_POSE, 0)
    assert (fx["dx"], fx["dy"]) == pytest.approx((gx - tx, gy - ty), abs=0.05)
    assert fx["dangle_deg"] == pytest.approx(pose[2], abs=0.02)
    # tâm hai lỗ đúng chỗ (ROI đã đi theo vật)
    for k, name in enumerate(("lo_trai", "lo_phai")):
        assert (res[name]["cx"], res[name]["cy"]) == pytest.approx(hole_gt(pose, k), abs=0.05)
    assert res["be_rong_ranh"]["width"] == pytest.approx(PLATE["slot"][2], abs=0.05)
    line_err = (res["canh_tren"]["angle_deg"] - pose[2] + 90) % 180 - 90      # đường thẳng: góc mod 180
    assert abs(line_err) < 0.05
    assert res["vet_ban"]["count"] == 0


def test_results_mapped_back_to_train_frame_repeat(pipe, train_img):
    """Đổi tâm rãnh (giữa 2 cạnh Caliper, đo theo fx_2lo) về hệ ảnh train: mọi ảnh phải ra cùng một điểm.

    Ghi chú (phát hiện buổi 11): làm vậy với lo_phai (đo theo fx_mau, Fixture từ mẫu F) lệch tới ~0.3 px:
    góc của PatternMatch sai ~0.03° × cánh tay đòn 250 px tới lỗ phải ≈ 0.13 px, cộng sai vị trí mẫu.
    Vì thế các phép đo chính xác dùng fx_2lo (góc từ hai lỗ cách nhau 240 px).
    """
    def center(res):
        st = res.steps["be_rong_ranh"]
        e = st.result["edges"]
        return st.to_train((e[0]["x"] + e[1]["x"]) / 2, (e[0]["y"] + e[1]["y"]) / 2)

    ref = center(pipe.run(train_img))
    pts = [center(pipe.run(make_plate(pose, seed=3))) for pose in POSES]
    assert np.allclose(pts, [ref] * len(pts), atol=0.05)


def test_without_fixture_roi_misses(train_img, pipe):
    """Đối chứng: cùng ROI nhưng KHÔNG gắn fixture ⇒ vật xoay 38° là đo hụt / đo sai."""
    step = pipe.step("be_rong_ranh")
    fixed = Pipeline().add_tool("w", step.tool, step.roi)
    r = fixed.run(make_plate((318.6, 243.2, 38.0), seed=7))["w"]
    assert r.values.get("width") is None or abs(r["width"] - PLATE["slot"][2]) > 1


def test_missing_mark_skips_dependent_steps_and_never_reports_ok(pipe):
    res = pipe.run(make_plate((329.0, 241.5, 20.0), mark=False, seed=7))
    assert not res.success and not res.passed
    assert res["dinh_vi"]["count"] == 0
    assert not res.steps["fx_mau"].success
    for name in ("lo_trai", "lo_phai", "be_rong_ranh", "canh_tren", "vet_ban"):
        assert res.steps[name].skipped, name
        assert res.steps[name].roi is None                    # không có ROI nào được dùng
    assert "lo_trai" in res["fx_2lo"].message                 # báo rõ nguồn nào hỏng


def test_defect_and_wrong_slot_are_detected(pipe):
    res = pipe.run(make_plate((308.2, 247.6, -12.0), spot=True, seed=7))
    assert res.success and not res.passed and res["vet_ban"]["count"] == 1
    cu, cv, _ = PLATE["spot"]
    sx, sy = plate_to_image((308.2, 247.6, -12.0), cu, cv)
    b = res["vet_ban"]["blobs"][0]
    assert (b["cx"], b["cy"]) == pytest.approx((sx, sy), abs=0.3)
    res = pipe.run(make_plate((337.5, 233.0, 9.0), slot_width=27.0, seed=7))
    assert res["be_rong_ranh"]["width"] == pytest.approx(27.0, abs=0.05)


def test_no_state_leaks_between_runs(pipe):
    """Ảnh tốt → ảnh mất dấu → ảnh tốt: lần giữa phải lỗi (không dùng lại T của ảnh trước), lần sau phải đúng lại."""
    good = make_plate(POSES[2], seed=5)
    assert pipe.run(good).passed
    assert not pipe.run(make_plate(POSES[3], mark=False, seed=5)).success
    assert pipe.run(good)["lo_trai"]["cx"] == pytest.approx(hole_gt(POSES[2], 0)[0], abs=0.05)


# --- lưu / nạp + nét vẽ -----------------------------------------------------------------------------

def test_save_load_round_trip_gives_same_results(pipe, tmp_path):
    path = save_pipeline(tmp_path / "p.json", pipe, "samples/plate/train.png")
    d = json.loads(path.read_text(encoding="utf-8"))
    assert d["format"] == "vision_toolkit.pipeline" and d["image"] == "samples/plate/train.png"
    assert [s["type"] for s in d["steps"]].count("fixture") == 2
    p2, info = load_pipeline(path)
    assert p2.trained and p2.names() == pipe.names() and info["image"] == "samples/plate/train.png"
    img = make_plate(POSES[1], seed=9)
    a, b = pipe.run(img), p2.run(img)
    for name in ("lo_trai", "be_rong_ranh"):
        assert a[name].values.get("cx", a[name].values.get("width")) == \
            pytest.approx(b[name].values.get("cx", b[name].values.get("width")))


def test_load_bad_pipeline_reports_step(tmp_path):
    good = Pipeline("x").add_tool("a", CircleFinderTool(), AnnulusROI(10, 10, 2, 5)).to_dict()
    good["steps"].append({"type": "fixture", "name": "fx", "sources": ["khong_co"]})
    with pytest.raises(ValueError, match="Bước 2"):
        Pipeline.from_dict(good)
    with pytest.raises(ValueError, match="format"):
        Pipeline.from_dict({"format": "khac"})
    (tmp_path / "hong.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON hỏng"):
        load_pipeline(tmp_path / "hong.json")


def test_shipped_job_file_runs(train_img):
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    p, info = load_pipeline(root / "vision_toolkit" / "jobs" / "buoi11_tam_chi_tiet.json")
    assert p.trained and info["image"] == "samples/plate/train.png"
    assert p.run(make_plate(POSES[2], seed=2)).passed


def test_roi_outline_and_axis_graphics():
    assert len(roi_outline(RectROI(0, 0, 4, 2))[0]) == 5
    assert len(roi_outline(AnnulusROI(0, 0, 2, 5))) == 2                       # vòng trong + vòng ngoài
    assert len(roi_outline(AnnulusROI(0, 0, 2, 5, 0, 90))) == 1                # cung: một đường khép kín
    c = roi_outline(RotatedRectROI(10, 10, 4, 2, 90))[0]
    assert c[0] == c[-1]
    g = axis_graphics(Transform2D(100, 50, 90), 60)
    tip_x = g[0].points[1]
    assert tip_x == pytest.approx((100, 110))               # trục x của vật xoay 90° ⇒ chỉ xuống dưới màn hình
