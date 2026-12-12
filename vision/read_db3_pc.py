"""RealSense SDK 없이 PC에서 .db3(librealsense 2.59 ROS2 bag) 읽기.

.db3는 SQLite 파일이고 컬러·뎁스 프레임이 PNG(무손실)로 들어 있어서
파이썬 기본 sqlite3 + 이미 있는 numpy·cv2만으로 읽을 수 있다. 파일은 읽기 전용으로 연다.

쓰기:
  python read_db3_pc.py count OUT.csv BAGS_DIR      # 폴더 안 모든 .db3의 컬러·뎁스 프레임 수를 옆 .json 기록과 비교
  python read_db3_pc.py decode OUT.csv FILE.db3     # 한 파일의 모든 프레임을 실제로 풀어 봄 (프레임별 한 줄)
"""
import csv, glob, json, os, sqlite3, struct, sys

T_DEPTH = "/device_0/sensor_0/Depth_0/image/data/compressedDepth"
T_COLOR = "/device_0/sensor_1/Color_0/image/data/compressed"
PNG = b"\x89PNG\r\n\x1a\n"


def ro(path):
    return sqlite3.connect("file:" + path.replace("\\", "/") + "?mode=ro", uri=True)


def topic_ids(c):
    return {name: tid for tid, name in c.execute("select id,name from topics")}


def cdr_string(c, tid):
    d = c.execute("select data from messages where topic_id=? order by id limit 1", (tid,)).fetchone()[0]
    n = struct.unpack_from("<I", d, 4)[0]
    return d[8:8 + n].rstrip(b"\x00").decode("utf-8", "replace")


def kv(s):
    return dict(x.split("=", 1) for x in s.split(";") if "=" in x)


def count(out, bags):
    rows = []
    for p in sorted(glob.glob(os.path.join(bags, "**", "*.db3"), recursive=True)):
        r = {"file": os.path.relpath(p, bags).replace("\\", "/"), "size_bytes": os.path.getsize(p)}
        try:
            c = ro(p)
            t = topic_ids(c)
            n = dict(c.execute("select topic_id,count(*) from messages group by topic_id"))
            r["depth_msgs"], r["color_msgs"] = n.get(t.get(T_DEPTH), 0), n.get(t.get(T_COLOR), 0)
            for k, tid in (("depth", t.get(T_DEPTH)), ("color", t.get(T_COLOR))):
                a, b = c.execute("select min(timestamp),max(timestamp) from messages where topic_id=?", (tid,)).fetchone()
                r[f"{k}_span_s"] = round((b - a) / 1e9, 3) if a is not None else ""
            c.close()
            r["open"] = "ok"
        except Exception as e:
            r["open"] = f"fail: {e}"
        j = os.path.splitext(p)[0] + ".json"
        if os.path.exists(j):
            m = json.load(open(j, encoding="utf-8"))
            r["json_frames_in_bag"] = m.get("frames_in_bag", "")
            r["json_bag_duration_s"] = m.get("bag_duration_s", "")
            r["json_fps"] = m.get("fps", "")
            if r["open"] == "ok" and r["json_frames_in_bag"] != "":
                f = r["json_frames_in_bag"]
                r["match"] = "same" if f == r["depth_msgs"] == r["color_msgs"] else (
                    "depth_same" if f == r["depth_msgs"] else ("color_same" if f == r["color_msgs"] else "differ"))
        rows.append(r)
        print(r, flush=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def decode(out, path):
    import cv2
    import numpy as np
    c = ro(path)
    t = topic_ids(c)
    for name in ("/device_0/info", "/device_0/sensor_0/Depth_0/camera_info", "/device_0/sensor_1/Color_0/camera_info"):
        print(name, "|", cdr_string(c, t[name]))
    rows = []
    for kind, topic in (("depth", T_DEPTH), ("color", T_COLOR)):
        meta = [kv(cdr_string_blob(d)) for (d,) in c.execute(
            "select data from messages where topic_id=? order by id", (t[topic.replace("/data/compressedDepth", "/metadata").replace("/data/compressed", "/metadata")],))]
        k = 0
        for ts, d in c.execute("select timestamp,data from messages where topic_id=? order by id", (t[topic],)):
            i = d.find(PNG)
            fmt = d[:i].split(b"\x00")
            fmt = next((x.decode() for x in fmt if b"png" in x), "")
            img = cv2.imdecode(np.frombuffer(d, np.uint8, offset=i), cv2.IMREAD_UNCHANGED)
            r = {"kind": kind, "i": k, "bag_time_s": round(ts / 1e9, 4), "format": fmt,
                 "frame_number": meta[k].get("Frame number", "") if k < len(meta) else "",
                 "decoded": int(img is not None)}
            if img is not None:
                r["shape"] = "x".join(map(str, img.shape))
                r["dtype"] = str(img.dtype)
                if kind == "depth":
                    v = img[img > 0]
                    r["valid_ratio"] = round(v.size / img.size, 4)
                    r["median_mm"] = int(np.median(v)) if v.size else ""
                    h, w = img.shape
                    cc = img[h // 2 - 10:h // 2 + 10, w // 2 - 10:w // 2 + 10]
                    cc = cc[cc > 0]
                    r["center20_median_mm"] = int(np.median(cc)) if cc.size else ""
                else:
                    r["mean_bgr"] = "/".join(f"{x:.1f}" for x in img.reshape(-1, 3).mean(0))
            rows.append(r)
            k += 1
    c.close()
    keys = []
    for r in rows:
        keys += [x for x in r if x not in keys]
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    for kind in ("depth", "color"):
        rr = [r for r in rows if r["kind"] == kind]
        fn = [int(r["frame_number"]) for r in rr if r["frame_number"] != ""]
        gaps = sum(1 for a, b in zip(fn, fn[1:]) if b - a != 1)
        print(kind, "msgs", len(rr), "decoded", sum(r["decoded"] for r in rr), "shapes", sorted({r.get("shape") for r in rr}),
              "dtypes", sorted({r.get("dtype") for r in rr}), "formats", sorted({r["format"] for r in rr}),
              "frame_number", (fn[0], fn[-1]) if fn else None, "gaps", gaps,
              "span_s", round(rr[-1]["bag_time_s"] - rr[0]["bag_time_s"], 3))
    d = [r for r in rows if r["kind"] == "depth"]
    print("depth valid_ratio min/median", min(r["valid_ratio"] for r in d), sorted(r["valid_ratio"] for r in d)[len(d) // 2],
          "center20 median mm (median over frames)", sorted(r["center20_median_mm"] for r in d if r["center20_median_mm"] != "")[len(d) // 2])


def cdr_string_blob(d):
    n = struct.unpack_from("<I", d, 4)[0]
    return d[8:8 + n].rstrip(b"\x00").decode("utf-8", "replace")


if __name__ == "__main__":
    {"count": count, "decode": decode}[sys.argv[1]](sys.argv[2], sys.argv[3])
