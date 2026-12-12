#!/usr/bin/env python3
"""F0 작업대 평면과 F3 잡을 지점·방향 계산 (numpy만). dashboard.py(실시간)와 measure_f23.py(녹화 재계산)가 같은 함수를 쓴다.

좌표: 카메라 좌표 mm (X 오른쪽, Y 아래, Z 앞). 깊이는 컬러에 정렬(align)된 것만 쓴다. K = (fx, fy, cx, cy) 컬러 내부 파라미터.

F0 (기획서 4절): 빈 작업대 깊이 1초 → 화소별 중앙값 → RANSAC 평면. 평면 식 n·p + d = 0, n은 카메라 쪽을 보게 잡는다 (d > 0).
   높이 = n·p + d (작업대 위가 +). 값: RANSAC 300번, 안쪽 문턱 5 mm, 4화소마다 한 점 (12-07 f5_holds.py와 같은 값).
F3 (기획서 4절): 물체 박스 안 점만 → ① F2 깊이(Z) ±50 mm 밖 버림 ② 평면에서 10 mm 이내 버림 → 지점 = 남은 점의 중앙값,
   방향 = 남은 점을 평면에 눌러 PCA한 주축의 수직 (평면 안에서). 각도 기준축 ex = 카메라 X축을 평면에 눌러 놓은 방향, ey = n × ex.
   주축 각도 axis_deg = atan2(a·ey, a·ex) (0 이상 180 미만, 축은 앞뒤가 없다). 잡는 방향 grip_deg = axis_deg + 90 (mod 180).
   elong = 주축 길이 / 수직축 길이 (표준편차 비). 1에 가까우면 주축이 없다 (세운 텀블러 = 대조군, 화살표가 도는 게 정상).
"""
import numpy as np

PLANE_ITERS, PLANE_THR_MM, PLANE_STEP = 300, 5.0, 4
PLANE_Z_MAX_MM = 2000.0   # 이보다 먼 점은 평면 맞춤에 안 씀 (방 뒤쪽)
F3_Z_BAND_MM = 50.0       # ① F2 깊이 ±5cm
F3_PLANE_MM = 10.0        # ② 평면 1cm 이내 버림
F3_MIN_PTS = 30
F3_STEP = 2               # 박스 안 2화소마다 한 점


def deproject(z_mm, K, step=1, x0=0, y0=0):
    """깊이 그림(mm, 0 = 없음)의 일부 → (N, 3) 점과 화소 (u, v). x0, y0는 이 그림 조각의 왼쪽 위 화소."""
    fx, fy, cx, cy = K
    sub = z_mm[::step, ::step]
    vs, us = np.nonzero(sub > 0)
    z = sub[vs, us].astype(np.float64)
    u = us * step + x0
    v = vs * step + y0
    return np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], axis=-1), u, v


def fit_plane(P, seed=0, iters=PLANE_ITERS, thr=PLANE_THR_MM):
    """RANSAC + 안쪽 점 SVD. 반환 dict(n, d, inlier_ratio, rms_mm, n_points) 또는 None."""
    if len(P) < 50:
        return None
    rng = np.random.default_rng(seed)
    best, best_n = None, -1
    for _ in range(iters):
        p0, p1, p2 = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(p1 - p0, p2 - p0)
        L = np.linalg.norm(n)
        if L < 1e-6:
            continue
        n = n / L
        d = -float(n @ p0)
        c = int((np.abs(P @ n + d) < thr).sum())
        if c > best_n:
            best, best_n = (n, d), c
    if best is None:
        return None
    n, d = best
    inl = P[np.abs(P @ n + d) < thr]
    c = inl.mean(axis=0)
    n = np.linalg.svd(inl - c, full_matrices=False)[2][-1]
    d = -float(n @ c)
    if d < 0:  # 카메라(원점)가 평면 위쪽(+)에 오게
        n, d = -n, -d
    res = inl @ n + d
    return {"n": [float(x) for x in n], "d": float(d), "inlier_ratio": float(len(inl) / len(P)),
            "rms_mm": float(np.sqrt(np.mean(res ** 2))), "n_points": int(len(P))}


def median_depth(frames):
    """같은 크기 깊이 그림 여러 장 → 화소별 중앙값 (0은 빼고 셈, 절반 넘게 0이면 0)."""
    st = np.stack(frames).astype(np.float32)
    st[st == 0] = np.nan
    valid = np.isfinite(st).sum(axis=0)
    with np.errstate(all="ignore"):
        med = np.nanmedian(st, axis=0)
    med[(valid * 2 < len(frames)) | ~np.isfinite(med)] = 0
    return med


def plane_from_depth(z_mm, K, exclude=(), pad=15):
    """깊이 그림(mm) → 평면. exclude = 빼고 맞출 박스들 (x1, y1, x2, y2). 덧붙이는 값: 카메라 높이, 내려다보는 각."""
    z = z_mm.copy()
    z[z > PLANE_Z_MAX_MM] = 0
    h, w = z.shape
    for x1, y1, x2, y2 in exclude:
        z[max(int(y1) - pad, 0):min(int(y2) + pad, h), max(int(x1) - pad, 0):min(int(x2) + pad, w)] = 0
    P, _, _ = deproject(z, K, PLANE_STEP)
    pl = fit_plane(P)
    if pl is None:
        return None
    pl["camera_height_mm"] = pl["d"]  # 원점(카메라)에서 평면까지
    pl["look_down_deg"] = float(np.degrees(np.arcsin(min(1.0, abs(pl["n"][2])))))  # 광축과 평면 사이 각 (90 = 수직으로 내려다봄)
    pl["valid_pct"] = float(100.0 * np.count_nonzero(z) / z.size)
    return pl


def plane_axes(n):
    """평면 안의 기준축 ex(카메라 X축을 평면에 눌러 놓은 것), ey = n × ex."""
    n = np.asarray(n, float)
    ex = np.array([1.0, 0.0, 0.0]) - n[0] * n
    ex /= np.linalg.norm(ex)
    return ex, np.cross(n, ex)


def grasp(depth_mm, box, z_f2_mm, K, plane, step=F3_STEP):
    """F3. depth_mm = 정렬 깊이 전체(mm), box = (x1, y1, x2, y2), z_f2_mm = F2 깊이(그 프레임의 영역 중앙값, EMA 전).
    반환 dict 또는 None(점 부족). plane이 None이면 ②와 방향 없이 지점만."""
    h, w = depth_mm.shape
    x1, y1 = max(int(box[0]), 0), max(int(box[1]), 0)
    x2, y2 = min(int(box[2]) + 1, w), min(int(box[3]) + 1, h)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    P, _, _ = deproject(depth_mm[y1:y2, x1:x2], K, step, x1, y1)
    n_box = len(P)
    P = P[np.abs(P[:, 2] - z_f2_mm) <= F3_Z_BAND_MM]
    n_band = len(P)
    out = {"n_box": int(n_box), "n_band": int(n_band), "n_used": int(n_band), "pt": None, "axis_deg": None, "grip_deg": None,
           "elong": None, "height_mm": None}
    if plane is None:
        if n_band >= F3_MIN_PTS:
            out["pt"] = [float(x) for x in np.median(P, axis=0)]
        return out
    n, d = np.asarray(plane["n"], float), float(plane["d"])
    hgt = P @ n + d
    keep = hgt > F3_PLANE_MM
    P, hgt = P[keep], hgt[keep]
    out["n_used"] = int(len(P))
    if len(P) < F3_MIN_PTS:
        return out
    pt = np.median(P, axis=0)
    ex, ey = plane_axes(n)
    Q = np.stack([P @ ex, P @ ey], axis=-1)
    Q = Q - Q.mean(axis=0)
    evals, evecs = np.linalg.eigh(Q.T @ Q / len(Q))
    a = evecs[:, 1]  # 큰 고윳값 쪽 = 주축
    axis_deg = float(np.degrees(np.arctan2(a[1], a[0])) % 180.0)
    out.update({"pt": [float(x) for x in pt], "axis_deg": axis_deg, "grip_deg": float((axis_deg + 90.0) % 180.0),
                "elong": float(np.sqrt(max(evals[1], 1e-9) / max(evals[0], 1e-9))),
                "height_mm": float(np.median(hgt))})
    return out


F3_TOP_BAND_MM = 8.0  # D3: 윗면 점 = 평면에서의 높이가 (높이 중앙값 ± 이 값) 안인 점


def grasp_d3(depth_mm, box, z_f2_mm, K, plane, step=F3_STEP):
    """사다리 D3: 윗면 점 + 가장 작은 사각형. grasp()(D2)와 같은 점에서 시작한다
    (박스 안, F2 깊이 ±F3_Z_BAND_MM, 평면에서 F3_PLANE_MM 넘게 뜬 점). 다른 것은 방향을 내는 법 하나다:
      ① 그 점들의 높이 중앙값 ± F3_TOP_BAND_MM 안의 점만 남긴다 (윗면)
      ② 평면 안 좌표(ex, ey)에서 그 점들의 볼록 껍질을 감싸는 가장 작은 넓이의 사각형(cv2.minAreaRect)을 구한다
      ③ 사각형 긴 변의 방향이 axis_deg (0 이상 180 미만), grip_deg = axis_deg + 90
    지점(pt)과 높이(height_mm)는 D2와 같은 값(모든 점의 중앙값)이다. 평면이 없으면 None."""
    import cv2
    if plane is None:
        return None
    h, w = depth_mm.shape
    x1, y1 = max(int(box[0]), 0), max(int(box[1]), 0)
    x2, y2 = min(int(box[2]) + 1, w), min(int(box[3]) + 1, h)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    P, _, _ = deproject(depth_mm[y1:y2, x1:x2], K, step, x1, y1)
    n_box = len(P)
    P = P[np.abs(P[:, 2] - z_f2_mm) <= F3_Z_BAND_MM]
    n_band = len(P)
    n, d = np.asarray(plane["n"], float), float(plane["d"])
    hgt = P @ n + d
    keep = hgt > F3_PLANE_MM
    P, hgt = P[keep], hgt[keep]
    out = {"n_box": int(n_box), "n_band": int(n_band), "n_used": int(len(P)), "n_top": 0, "pt": None, "axis_deg": None, "grip_deg": None,
           "elong": None, "height_mm": None, "rect_long_mm": None, "rect_short_mm": None}
    if len(P) < F3_MIN_PTS:
        return out
    hm = float(np.median(hgt))
    T = P[np.abs(hgt - hm) <= F3_TOP_BAND_MM]
    out["n_top"] = int(len(T))
    if len(T) < F3_MIN_PTS:
        return out
    ex, ey = plane_axes(n)
    Q = np.stack([T @ ex, T @ ey], axis=-1).astype(np.float32)
    (_, (rw, rh), ang) = cv2.minAreaRect(cv2.convexHull(Q))
    axis_deg = float((ang if rw >= rh else ang + 90.0) % 180.0)
    lo, sh = float(max(rw, rh)), float(min(rw, rh))
    out.update({"pt": [float(x) for x in np.median(P, axis=0)], "axis_deg": axis_deg, "grip_deg": float((axis_deg + 90.0) % 180.0),
                "elong": lo / max(sh, 1e-6), "height_mm": hm, "rect_long_mm": lo, "rect_short_mm": sh})
    return out


def grip_segment(g, plane, half_mm=40.0):
    """화살표를 그릴 3D 두 끝점 (잡는 방향, 지점을 지나 평면과 나란히)."""
    ex, ey = plane_axes(plane["n"])
    t = np.radians(g["grip_deg"])
    v = np.cos(t) * ex + np.sin(t) * ey
    p = np.asarray(g["pt"], float)
    return p - half_mm * v, p + half_mm * v


def project(p, K):
    fx, fy, cx, cy = K
    return float(p[0] * fx / p[2] + cx), float(p[1] * fy / p[2] + cy)


def ang_diff180(a, b):
    """축 각도 차이 (−90, 90]."""
    d = (a - b) % 180.0
    return d - 180.0 if d > 90.0 else d
