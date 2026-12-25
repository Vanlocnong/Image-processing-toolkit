"""Buổi 18: hiệu chuẩn pixel → mm. Đáp án luôn là ma trận camera G (mm → px) đã dùng để vẽ ảnh."""
import json

import numpy as np
import pytest

from tests.synthetic import PART_GAUGES, part_pipeline, part_scene, plane_camera, render_plane, target_scene
from vision_toolkit.calibration.pixel_to_mm import (HOMOGRAPHY, SCALE, Calibration, CalibrationError, apply_h, calibrate, ellipse_shift,
                                                    fit_homography, fit_scale)
from vision_toolkit.calibration.target import A4_TARGET, calibrate_from_image, detect_target, warnings
from vision_toolkit.core import GaugeStep, Pipeline, ToolResult, Transform2D
from vision_toolkit.io.calibration_file import load_calibration, save_calibration
from vision_toolkit.io.job_file import CALIBRATION, job_kind
from vision_toolkit.io.pipeline_file import load_pipeline, save_pipeline
from vision_toolkit.tools import GaugeTool

CAM = dict(tilt=10.0, pitch=3.0)
G0 = plane_camera(shift=(-10, -10), **CAM)
GRID = np.array([(i * 10.0, j * 10.0) for i, j, _ in A4_TARGET.dots()])


def true_calibration(G=G0, size=(1280, 960)):
    return calibrate(apply_h(G, GRID), GRID, image_size=size)


@pytest.fixture(scope="module")
def board():
    return render_plane(G0, target_scene(), seed=1)


@pytest.fixture(scope="module")
def measured(board):
    return calibrate_from_image(board)


# --- toán ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("cam", [{}, dict(tilt=10), dict(tilt=35, pitch=-20, roll=130), dict(roll=90)])
def test_homography_recovers_exact_camera(cam):
    G = plane_camera(**cam)
    H = fit_homography(apply_h(G, GRID), GRID)
    p = np.array([[0, 0], [1279, 0], [1279, 959], [0, 959.0]])
    assert np.abs(apply_h(H, p) - apply_h(np.linalg.inv(G), p)).max() < 1e-7


def test_homography_matches_opencv_on_noisy_points():
    import cv2
    px = apply_h(G0, GRID) + np.random.default_rng(0).normal(0, 0.3, GRID.shape)
    H, _ = cv2.findHomography(px, GRID, 0)
    p = np.array([[100, 100], [1200, 100], [1200, 900], [100, 900.0]])
    assert np.abs(apply_h(H, p) - apply_h(fit_homography(px, GRID), p)).max() < 1e-4


def test_scale_model_is_exact_when_camera_is_perpendicular_and_wrong_when_tilted():
    G = plane_camera(roll=33, shift=(5, -3))
    assert np.abs(apply_h(fit_scale(apply_h(G, GRID), GRID), apply_h(G, GRID)) - GRID).max() < 1e-9
    assert calibrate(apply_h(G0, GRID), GRID, SCALE).max_mm > 1.0
    assert true_calibration().max_mm < 1e-8


def test_scale_at_is_the_local_derivative():
    c = true_calibration()
    for x, y in ((200, 150), (640, 480), (1100, 800)):
        q = c.to_mm([(x + 0.5, y + 0.5), (x - 0.5, y + 0.5), (x - 0.5, y - 0.5), (x + 0.5, y - 0.5)])
        area = 0.5 * abs(sum(q[i][0] * q[i - 1][1] - q[i - 1][0] * q[i][1] for i in range(4)))
        assert c.scale_at(x, y) == pytest.approx(np.sqrt(area), rel=1e-6)
    lo, hi = c.scale_range()
    assert hi / lo > 1.1
    assert np.allclose(c.to_px(c.to_mm([(300, 400)])), [(300, 400)])


@pytest.mark.parametrize("px,mm,model", [
    (GRID[:3], GRID[:3], HOMOGRAPHY), (GRID[:17], GRID[:17], HOMOGRAPHY),          # quá ít điểm · một hàng thẳng
    (np.ones((20, 2)), GRID[:20], HOMOGRAPHY), (np.ones((20, 2)), GRID[:20], SCALE),
    (GRID, GRID[:5], HOMOGRAPHY), (GRID, GRID, "abc")])
def test_bad_points_are_refused(px, mm, model):
    with pytest.raises(CalibrationError):
        calibrate(px, mm, model)


def test_ellipse_shift_matches_sampled_circle():
    """Tâm elip tính bằng công thức = trọng tâm đa giác của 2000 điểm trên vòng tròn chiếu lên ảnh."""
    H = np.linalg.inv(plane_camera(tilt=35))
    c, d = np.array([[60.0, 40.0]]), 20.0
    t = np.linspace(0, 2 * np.pi, 2000, endpoint=False)
    p = apply_h(np.linalg.inv(H), c + d / 2 * np.column_stack([np.cos(t), np.sin(t)]))
    q = np.roll(p, -1, axis=0)
    w = p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]
    centroid = ((p + q) * w[:, None]).sum(axis=0) / (3 * w.sum())
    shift = ellipse_shift(H, c, np.array([d]))[0]
    assert np.hypot(*shift) > 0.3
    assert np.allclose(centroid - apply_h(np.linalg.inv(H), c)[0], shift, atol=1e-3)


# --- tìm tấm mẫu trên ảnh --------------------------------------------------------------------------

def test_detects_every_dot_and_matches_the_camera(measured):
    calib, det = measured
    assert len(det.px) == det.n_expected == 187 and det.n_dropped == 0 and warnings(calib, det) == []
    assert np.hypot(*(det.px - apply_h(G0, det.mm)).T).max() < 0.04
    p = np.array([[250, 200], [1050, 200], [1050, 750], [250, 750.0]])
    assert np.hypot(*(calib.to_mm(p) - apply_h(np.linalg.inv(G0), p)).T).max() < 0.002


@pytest.mark.parametrize("roll", [90, 180, 237])
def test_board_orientation_is_recognised(roll):
    """Quay tấm kiểu gì thì trục x của tấm vẫn là trục x: cần khi bước ngang ≠ bước dọc."""
    G = plane_camera(roll=roll, Z=560)
    det = detect_target(render_plane(G, target_scene(pitch=(10.0, 9.8))), pitch=(10.0, 9.8))
    assert len(det.px) > 150
    assert np.hypot(*(det.px - apply_h(G, det.mm)).T).max() < 0.06


def test_wrong_pitch_scales_every_measurement(board):
    """Quên đo lại tấm in co 1 %: sai số còn lại vẫn đẹp mà mọi số mm sai 1 %. Phần mềm không thể tự phát hiện."""
    ok, _ = calibrate_from_image(board)
    bad, _ = calibrate_from_image(board, pitch=(10.1, 10.1))
    assert bad.rms_mm < 0.002
    assert bad.distance((300, 300), (900, 600)) / ok.distance((300, 300), (900, 600)) == pytest.approx(1.01, abs=1e-4)


def test_partly_visible_board_still_works():
    det = detect_target(render_plane(plane_camera(shift=(-75, -10), **CAM), target_scene(), seed=2))
    assert 100 < len(det.px) < 187
    assert np.hypot(*(det.px - apply_h(plane_camera(shift=(-75, -10), **CAM), det.mm)).T).max() < 0.05


def test_dirty_dot_is_dropped():
    img = render_plane(G0, target_scene(stain=((5, 3), 2.5, 0.5, 1.2)), seed=3)
    calib, det = calibrate_from_image(img)
    assert det.n_dropped == 1 and not ((det.ij == (5, 3)).all(axis=1)).any()
    assert any("loại 1 chấm" in w for w in warnings(calib, det))


def test_lens_distortion_is_reported():
    calib, det = calibrate_from_image(render_plane(G0, target_scene(), seed=4, k1=0.02))
    assert any("ống kính méo" in w for w in warnings(calib, det))


def test_mirrored_blank_and_unrelated_images_are_refused(board):
    with pytest.raises(CalibrationError, match="LẬT GƯƠNG"):
        detect_target(board[:, ::-1].copy())
    with pytest.raises(CalibrationError):
        detect_target(np.full((200, 300), 128, np.uint8))
    with pytest.raises(CalibrationError):
        detect_target(render_plane(plane_camera(**CAM), part_scene()))
    with pytest.raises(CalibrationError):
        detect_target(board, pitch=(0, 10))


# --- Gauge bằng mm ----------------------------------------------------------------------------------

def pt(x, y):
    return ToolResult("Blob", pose=Transform2D(x, y))


def ln(x, y, a):
    return ToolResult("LineFinder", pose=Transform2D(x, y, a))


def px_line(p, q):
    a, b = apply_h(G0, [p, q])
    return ln(*a, np.degrees(np.arctan2(*(b - a)[::-1])))


def test_gauge_mm_measures_true_plane_geometry():
    c = true_calibration()
    a, b = apply_h(G0, [(-20, 5), (40, 5)])
    r = GaugeTool(mode="distance", nominal=60, unit="mm").run_results([pt(*a), pt(*b)], calib=c)
    assert r["measured"] == pytest.approx(60, abs=1e-6) and r["unit"] == "mm" and r.passed
    r = GaugeTool(mode="point_line", nominal=30, unit="mm").run_results([pt(*a), px_line((-50, 35), (50, 35))], calib=c)
    assert r["measured"] == pytest.approx(30, abs=1e-6)
    lines = [px_line((0, 0), (50, 0)), px_line((0, 0), (0, 50))]
    assert GaugeTool(mode="angle", nominal=90, unit="mm").run_results(lines, calib=c)["measured"] == pytest.approx(90, abs=1e-6)
    assert abs(GaugeTool(mode="angle", nominal=90).run_results(lines)["measured"] - 90) > 0.05      # góc trên ảnh khác góc thật


def test_hole_center_is_corrected_for_tilt():
    """Lỗ Ø40 mm chụp nghiêng: tâm elip lệch tâm thật. Gauge mm phải ra khoảng cách tới tâm THẬT."""
    c = true_calibration()
    hole, d = np.array([[30.0, 10.0]]), 40.0
    e = apply_h(G0, hole)[0] + ellipse_shift(c.H, hole, np.array([d]))[0]
    r_px = d / 2 / c.scale_at(*e)
    circle = ToolResult("CircleFinder", values={"cx": e[0], "cy": e[1], "r": r_px}, pose=Transform2D(*e))
    ref = pt(*apply_h(G0, [(-40, 10)])[0])
    r = GaugeTool(mode="distance", nominal=70, unit="mm").run_results([ref, circle], calib=c)
    assert r["measured"] == pytest.approx(70, abs=0.001)
    assert abs(c.distance((ref.pose.tx, ref.pose.ty), e) - 70) > 0.1


def test_gauge_mm_value_fields():
    c = true_calibration()
    blob = ToolResult("Blob", values={"blobs": [{"area": 1.0, "cx": 0, "cy": 0}, {"area": 100.0, "cx": 900.0, "cy": 500.0}]})
    r = GaugeTool(unit="mm").run_results([blob], "blobs.1.area", c)
    assert r["measured"] == pytest.approx(100 * c.scale_at(900, 500) ** 2) and r["unit"] == "mm²"      # tỷ lệ tại ĐÚNG blob số 1
    with pytest.raises(ValueError, match="mm"):
        GaugeTool(unit="mm").check_sources(1, "mtf50")


def test_gauge_mm_without_calibration_never_passes():
    r = GaugeTool(mode="distance", nominal=60, unit="mm", tol_minus=1e5, tol_plus=1e5).run_results([pt(0, 0), pt(1, 1)])
    assert not r.success and "hiệu chuẩn" in r.message


def test_extrapolation_is_flagged():
    c = true_calibration()
    a, b = apply_h(G0, [(0, 0), (180, 0)])
    assert "ngoại suy" in GaugeTool(mode="distance", nominal=180, unit="mm").run_results([pt(*a), pt(*b)], calib=c).message


# --- cả chuỗi: hiệu chuẩn → job → đo chi tiết -----------------------------------------------------------

@pytest.fixture(scope="module")
def job(measured):
    G = plane_camera(**CAM)
    return part_pipeline(render_plane(G, part_scene(), seed=5), G, measured[0])


@pytest.mark.parametrize("shift,roll", [((-26, 8), 4), ((26, -8), -5), ((10, 14), 12)])
def test_same_part_measures_the_same_mm_anywhere(job, shift, roll):
    res = job.run(render_plane(plane_camera(shift=shift, roll=roll, **CAM), part_scene(), seed=6))
    assert res.passed, [f"{n}: {s.result.message}" for n, s in res.steps.items() if s.status != "OK"]
    for name, mode, _, _, nominal, _ in PART_GAUGES:
        assert res[name]["measured"] == pytest.approx(nominal, abs=0.01 if mode != "angle" else 0.03), name


def test_real_defect_is_caught_in_mm(job):
    res = job.run(render_plane(plane_camera(**CAM), part_scene(slot_width=10.1), seed=7))
    assert res["g_rong_ranh"]["measured"] == pytest.approx(10.1, abs=0.01)
    assert [n for n, s in res.steps.items() if s.status != "OK"] == ["g_rong_ranh"]


def test_other_image_size_fails_mm_gauges_only(job):
    img = render_plane(plane_camera(**CAM), part_scene(), seed=5)
    res = job.run(np.pad(img, ((0, 40), (0, 0)), mode="edge"))
    assert res.verdict == "LỖI"
    for s in job.steps:
        assert res[s.name].success is not isinstance(s, GaugeStep)
    assert "khác cỡ" in res["g_kc_2lo"].message


def test_files_round_trip(job, measured, tmp_path):
    f = save_calibration(tmp_path / "hiệu chuẩn.json", measured[0])
    assert job_kind(f) == CALIBRATION
    again = load_calibration(f)
    assert np.array_equal(again.H, measured[0].H) and again.image_size == (1280, 960) and again.summary() == measured[0].summary()
    p, info = load_pipeline(save_pipeline(tmp_path / "job.json", job))
    assert np.array_equal(p.calibration.H, job.calibration.H) and "calibration" not in info and p.to_dict() == job.to_dict()
    assert p.to_dict()["version"] == 3
    f.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        load_calibration(f)
    bad = json.loads(json.dumps(measured[0].to_dict()))
    bad["H"] = [[0, 0, 0]] * 3
    with pytest.raises(CalibrationError):
        Calibration.from_dict(bad)


def test_old_jobs_keep_their_version_and_unit():
    from pathlib import Path
    jobs = Path(__file__).resolve().parents[1] / "vision_toolkit" / "jobs"
    p, _ = load_pipeline(jobs / "buoi12_do_luong.json")
    assert p.calibration is None and p.to_dict()["version"] == 2 and all(
        s.tool.unit == "px" for s in p.steps if isinstance(s, GaugeStep))
    assert Pipeline.from_dict(p.to_dict()).to_dict() == p.to_dict()
