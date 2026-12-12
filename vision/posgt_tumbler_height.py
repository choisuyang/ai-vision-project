# 쓰는 법: POSGT_LIB=<pregrasp_mvp1.py 폴더> python3 posgt_tumbler_height.py <녹화.db3> ...  (녹화는 읽기 전용, 그림은 저장하지 않는다)
# 결과 노트 3절의 "깊이로 잰 텀블러 높이"를 낸 계산이다. 손이 없는 가운데 줄의 텀블러 덩어리(평면 위 10 mm 넘는 점, 중심에서 70 mm 안)에서 높은 쪽 5%의 중앙값.
# tumbler top height by depth: connected blob above plane nearest the f6 tumbler xyz, robust top = median of top 5% heights
import sys, json, glob, os, numpy as np, warnings, cv2
warnings.simplefilter("ignore"); sys.path.insert(0, os.environ.get("POSGT_LIB", "."))      # pregrasp_mvp1.py가 있는 폴더
import pregrasp_mvp1 as mvp
for db in sys.argv[1:]:
    base = db[:-4]; meta = json.load(open(base + ".json")); pl = meta.get("f0_plane")
    if not pl: print(db, "no plane"); continue
    lines = [json.loads(l) for l in open(base + "_f6.jsonl")]
    L = [l for l in lines if l.get("hand") is None and any(o["cls"] == "tumbler" and o.get("xyz") for o in l["objects"])]
    if not L: print(os.path.basename(db), "no hand-free tumbler line"); continue
    l = L[len(L) // 2]; xyz = np.array(next(o["xyz"] for o in l["objects"] if o["cls"] == "tumbler"), float)
    ds = mvp.DepthSource(db, pl); c = ds._open(); p = ds.par
    i = int(np.argmin(np.abs(p["ts"] - l["cam_ts_ms"])))
    zs = np.stack([ds._frame(c, j).astype(np.float64) for j in p["ids"][max(0, i-3):i+4]]); zs[zs == 0] = np.nan
    z = np.nanmedian(zs, axis=0) * p["units"] * 1000.0
    us, vs = np.meshgrid(np.arange(p["w"], dtype=float), np.arange(p["h"], dtype=float))
    P = np.stack([(us - p["ppx"]) / p["fx"] * z, (vs - p["ppy"]) / p["fy"] * z, z], -1) @ p["R"].T + p["T"]
    n = np.array(pl["n"]); hgt = P @ n + pl["d"]; ab = np.isfinite(hgt) & (hgt > 10)
    d3 = np.where(ab, np.linalg.norm(P - xyz, axis=-1), np.inf); seed = np.unravel_index(int(np.argmin(d3)), d3.shape)
    _, lab = cv2.connectedComponents(ab.astype(np.uint8), connectivity=8); b = lab == lab[seed]
    ex, ey = mvp.plane_axes(n); foot = np.array([xyz @ ex, xyz @ ey]); b &= np.hypot(P @ ex - foot[0], P @ ey - foot[1]) < 70
    h = np.sort(hgt[b]); top = h[int(len(h) * 0.95):]
    print(f"{os.path.basename(os.path.dirname(db))}/{os.path.basename(db)} plane at {pl['at']} d {pl['d']:.1f}: blob {len(h)} px, top height median(top5%) {np.median(top):.1f}, p50 {np.median(h):.1f}, range to obj {np.linalg.norm(xyz):.0f}")
