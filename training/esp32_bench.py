"""ESP32 모듈 성능 측정: 폴더의 JPEG를 ESP32에 보내(HTTP POST) 정확도와 처리시간을 잰다

사용법: python esp32_bench.py --host 192.168.4.1 --images D:\\Plate_images --method B [--csv out.csv]
640x480보다 큰 사진은 PC에서 줄여 JPEG(품질 90)로 다시 만들어 보낸다.
"""
import argparse
import csv
import json
import re
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

PLATE_RE = re.compile(r"\d{2,3}[가-힣]\d{4}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--method", default="B", choices=["A", "B", "C"])
    ap.add_argument("--csv", type=Path)
    a = ap.parse_args()
    url = f"http://{a.host}/recognize?method={a.method}"
    files = sorted(list(a.images.glob("*.jpg")) + list(a.images.glob("*.jpeg")))
    rows, ok, n_lab = [], 0, 0
    keys = ["t_decode_ms", "t_preprocess_ms", "t_detect_ms", "t_segment_ms", "t_classify_ms", "t_total_ms"]
    sums = {k: 0.0 for k in keys + ["roundtrip_ms"]}
    for f in files:
        im = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            continue
        h, w = im.shape[:2]
        if w > 640 or h > 480:
            s = min(640 / w, 480 / h)
            im = cv2.resize(im, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        jpg = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        t0 = time.perf_counter()
        req = urllib.request.Request(url, data=jpg, headers={"Content-Type": "image/jpeg"})
        r = json.loads(urllib.request.urlopen(req, timeout=30).read())
        rt = (time.perf_counter() - t0) * 1000
        m = PLATE_RE.search(f.stem)
        gt = m.group(0) if m else ""
        hit = bool(gt) and r["found"] and r["text"] == gt
        n_lab += bool(gt)
        ok += hit
        for k in keys:
            sums[k] += r[k]
        sums["roundtrip_ms"] += rt
        rows.append([f.name, gt, r["text"], int(hit), r["confidence"]] + [r[k] for k in keys] + [round(rt, 1)])
        print(f"{f.name}: {r['text'] or '-'} {'O' if hit else 'X'} 인식 {r['t_total_ms']:.0f}ms 디코딩 {r['t_decode_ms']:.0f}ms 왕복 {rt:.0f}ms")
    n = max(len(rows), 1)
    print(f"\n{r['module']} 방식 {a.method}: 정답 {ok}/{n_lab} ({100 * ok / max(n_lab, 1):.1f}%)")
    print("평균 ms: " + ", ".join(f"{k.replace('t_', '').replace('_ms', '')} {v / n:.1f}" for k, v in sums.items()))
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8-sig") as fp:
            wr = csv.writer(fp)
            wr.writerow(["file", "truth", "result", "match", "conf"] + keys + ["roundtrip_ms"])
            wr.writerows(rows)


if __name__ == "__main__":
    main()
