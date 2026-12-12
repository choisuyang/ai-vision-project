"""PC에서 pyrealsense2로 .db3를 재생해 (1) 프레임 수, (2) sqlite로 푼 PNG와 화소가 같은지,
(3) rs.align 정렬 뎁스와 파일 안 파라미터로 직접 계산한 정렬이 같은지 본다.

쓰기: python rs_play_align_pc.py FILE.db3 OUT.csv
파일은 읽기만 한다. 그림은 저장하지 않는다.
"""
import csv, sqlite3, struct, sys
import numpy as np
import cv2
import pyrealsense2 as rs

T_DEPTH = "/device_0/sensor_0/Depth_0/image/data/compressedDepth"
T_COLOR = "/device_0/sensor_1/Color_0/image/data/compressed"
PNG = b"\x89PNG\r\n\x1a\n"


def cdr_str(d):
    n = struct.unpack_from("<I", d, 4)[0]
    return d[8:8 + n].rstrip(b"\x00").decode()


def kv(s):
    return dict(x.split("=", 1) for x in s.split(";") if "=" in x)


def from_sqlite(path):
    """프레임 번호 → 그림, 그리고 파일에 적힌 내부·외부 파라미터."""
    c = sqlite3.connect("file:" + path.replace("\\", "/") + "?mode=ro", uri=True)
    t = {name: tid for tid, name in c.execute("select id,name from topics")}
    out = {}
    for kind, topic in (("depth", T_DEPTH), ("color", T_COLOR)):
        mt = topic.rsplit("/data/", 1)[0] + "/metadata"
        nums = [int(kv(cdr_str(d))["Frame number"]) for (d,) in c.execute("select data from messages where topic_id=? order by id", (t[mt],))]
        imgs = [cv2.imdecode(np.frombuffer(d, np.uint8, offset=d.find(PNG)), cv2.IMREAD_UNCHANGED)
                for (d,) in c.execute("select data from messages where topic_id=? order by id", (t[topic],))]
        out[kind] = dict(zip(nums, imgs))
    one = lambda name: cdr_str(c.execute("select data from messages where topic_id=?", (t[name],)).fetchone()[0])
    par = {"depth": kv(one("/device_0/sensor_0/Depth_0/camera_info")), "color": kv(one("/device_0/sensor_1/Color_0/camera_info")),
           "tf_color": kv(one("/device_0/sensor_1/Color_0/tf/ref_0")),
           "units": float(one("/device_0/sensor_0/option/Depth_Units/value"))}
    c.close()
    return out, par


def my_align(depth, di, ci, R, T, units):
    """rs.align(뎁스 → 컬러)을 따라 한 계산: 뎁스 화소의 두 모서리(±0.5)를 3D로 올려 컬러 화면에 내리고,
    그 사이 네모를 가장 가까운 값으로 채운다. 네모가 화면 밖으로 걸치면 버리지 않고 화면 안쪽만 채운다
    (12-08 확인: 걸친 네모를 버리면 rs.align보다 장당 약 370화소가 비고 약 1,100화소가 달라진다).
    왜곡 계수는 둘 다 0이라 핀홀로 계산한다."""
    ch, cw = int(ci["height"]), int(ci["width"])
    ys, xs = np.nonzero(depth)
    raw = depth[ys, xs]
    z = raw.astype(np.float64) * units

    def proj(o):
        X = (xs + o - di["ppx"]) / di["fx"] * z
        Y = (ys + o - di["ppy"]) / di["fy"] * z
        P = np.stack([X, Y, z], 1) @ R.T + T
        u = P[:, 0] / P[:, 2] * ci["fx"] + ci["ppx"]
        v = P[:, 1] / P[:, 2] * ci["fy"] + ci["ppy"]
        return (u + 0.5).astype(np.int32), (v + 0.5).astype(np.int32)   # C의 (int)(x + 0.5)

    x0, y0 = proj(-0.5)
    x1, y1 = proj(+0.5)
    ok = (x1 >= 0) & (y1 >= 0) & (x0 < cw) & (y0 < ch)
    x0, y0, x1, y1, raw = x0[ok], y0[ok], x1[ok], y1[ok], raw[ok]
    x0, x1 = np.clip(x0, 0, cw - 1), np.clip(x1, 0, cw - 1)
    y0, y1 = np.clip(y0, 0, ch - 1), np.clip(y1, 0, ch - 1)
    out = np.full((ch, cw), 65535, np.uint16)
    for dy in range(int((y1 - y0).max()) + 1):
        for dx in range(int((x1 - x0).max()) + 1):
            m = (y0 + dy <= y1) & (x0 + dx <= x1)
            np.minimum.at(out, (y0[m] + dy, x0[m] + dx), raw[m])
    out[out == 65535] = 0
    return out


def main():
    path, out_csv = sys.argv[1], sys.argv[2]
    sq, par = from_sqlite(path)
    print("sqlite frames", len(sq["color"]), len(sq["depth"]))

    cfg = rs.config()
    cfg.enable_device_from_file(path, repeat_playback=False)
    pipe = rs.pipeline()
    prof = pipe.start(cfg)
    pb = prof.get_device().as_playback()
    pb.set_real_time(False)
    print("rs", rs.__version__, "duration_s", pb.get_duration().total_seconds())
    dp = prof.get_stream(rs.stream.depth).as_video_stream_profile()
    cp = prof.get_stream(rs.stream.color).as_video_stream_profile()
    print("profiles", dp, "|", cp)
    i_d, i_c = dp.get_intrinsics(), cp.get_intrinsics()
    ex = dp.get_extrinsics_to(cp)
    units = prof.get_device().first_depth_sensor().get_depth_scale()
    print("rs depth intr", i_d, "| color intr", i_c)
    print("rs depth->color rotation", [round(x, 6) for x in ex.rotation], "translation", [round(x, 6) for x in ex.translation], "units", units)
    print("file tf_color", par["tf_color"], "| file units", par["units"])

    # 파일에 적힌 값만으로 만든 파라미터
    di = {k: float(par["depth"][k]) for k in ("fx", "fy", "ppx", "ppy")}
    ci = {k: float(par["color"][k]) for k in ("fx", "fy", "ppx", "ppy", "width", "height")}
    Rf = np.array([float(x) for x in par["tf_color"]["rotation"].split(",")]).reshape(3, 3)
    Tf = np.array([float(x) for x in par["tf_color"]["translation"].split(",")])
    Rrs = np.array(ex.rotation).reshape(3, 3).T      # librealsense는 열 우선으로 적는다
    Trs = np.array(ex.translation)
    cands = {"file_as_is(row-major)": (Rf, Tf), "file_colmajor": (Rf.T, Tf),
             "file_inverse": (Rf.T, -Rf.T @ Tf), "file_colmajor_inverse": (Rf, -Rf @ Tf), "rs_extrinsics": (Rrs, Trs)}
    for k, (R, T) in cands.items():
        print("cand", k, "max|R-Rrs|", float(np.abs(R - Rrs).max()), "max|T-Trs| mm", float(np.abs(T - Trs).max() * 1000))

    align = rs.align(rs.stream.color)
    rows, n_sets = [], 0
    while True:
        ok, fs = pipe.try_wait_for_frames(2000)
        if not ok:
            break
        d, c = fs.get_depth_frame(), fs.get_color_frame()
        if not d or not c:
            rows.append({"set": n_sets, "depth_no": d.get_frame_number() if d else "", "color_no": c.get_frame_number() if c else ""})
            n_sets += 1
            continue
        dn, cn = d.get_frame_number(), c.get_frame_number()
        da = np.asanyarray(d.get_data()).copy()
        ca = np.asanyarray(c.get_data()).copy()
        r = {"set": n_sets, "depth_no": dn, "color_no": cn, "depth_ts_ms": round(d.get_timestamp(), 3), "color_ts_ms": round(c.get_timestamp(), 3),
             "depth_eq_sqlite": int(dn in sq["depth"] and np.array_equal(da, sq["depth"][dn])),
             "color_eq_sqlite_bgr": int(cn in sq["color"] and np.array_equal(ca, sq["color"][cn])),
             "color_eq_sqlite_rgb": int(cn in sq["color"] and np.array_equal(ca, sq["color"][cn][:, :, ::-1]))}
        al = np.asanyarray(align.process(fs).get_depth_frame().get_data()).copy()
        r["align_valid"] = int((al > 0).sum())
        for k, (R, T) in cands.items():
            if n_sets > 0 and k not in ("rs_extrinsics", best):
                continue
            mine = my_align(sq["depth"][dn], di, ci, R, T, par["units"])
            both = (al > 0) & (mine > 0)
            diff = np.abs(al.astype(np.int32) - mine.astype(np.int32))
            r[f"{k}:same_px"] = int((al == mine).sum())
            r[f"{k}:only_rs"] = int(((al > 0) & (mine == 0)).sum())
            r[f"{k}:only_mine"] = int(((al == 0) & (mine > 0)).sum())
            r[f"{k}:both_diff_px"] = int((diff[both] > 0).sum())
            r[f"{k}:both_max_mm"] = int(diff[both].max()) if both.any() else ""
        if n_sets == 0:
            best = max((k for k in cands if k != "rs_extrinsics"), key=lambda k: r[f"{k}:same_px"])
            print("first frame, per candidate same_px of", al.size, {k: r[f"{k}:same_px"] for k in cands}, "-> best file reading:", best)
        rows.append(r)
        n_sets += 1
    pipe.stop()
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    full = [r for r in rows if "align_valid" in r]
    print("framesets", n_sets, "with both", len(full), "distinct depth", len({r["depth_no"] for r in rows if r["depth_no"] != ""}),
          "distinct color", len({r["color_no"] for r in rows if r["color_no"] != ""}))
    print("depth_no", full[0]["depth_no"], "~", full[-1]["depth_no"], "color_no", full[0]["color_no"], "~", full[-1]["color_no"],
          "color-depth no offsets", sorted({r["color_no"] - r["depth_no"] for r in full}),
          "ts diff ms min/max", min(r["color_ts_ms"] - r["depth_ts_ms"] for r in full), max(r["color_ts_ms"] - r["depth_ts_ms"] for r in full))
    for k in ("depth_eq_sqlite", "color_eq_sqlite_bgr", "color_eq_sqlite_rgb"):
        print(k, sum(r[k] for r in full), "/", len(full))
    for k in (best, "rs_extrinsics"):
        tot = len(full) * 640 * 480
        print(k, "same_px", sum(r[f"{k}:same_px"] for r in full), "/", tot, "only_rs", sum(r[f"{k}:only_rs"] for r in full),
              "only_mine", sum(r[f"{k}:only_mine"] for r in full), "both_diff_px", sum(r[f"{k}:both_diff_px"] for r in full),
              "both_max_mm", max(r[f"{k}:both_max_mm"] for r in full), "frames fully identical", sum(r[f"{k}:same_px"] == 640 * 480 for r in full))
    print("align_valid mean", sum(r["align_valid"] for r in full) / len(full))


if __name__ == "__main__":
    main()
