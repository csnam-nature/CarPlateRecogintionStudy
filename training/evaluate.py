"""폴더의 JPEG를 lpr-core + ONNX 분류기로 인식해 정확도/처리시간 측정 (PC 모듈과 같은 경로)

사용법: python evaluate.py --images ../dataset/synth_test --model ../models/char_cnn.onnx [--csv out.csv]
모델 파일명에 lprnet이 있으면 방식 B(LPRNet)로 평가한다.
정답은 labels.csv(file,plate) 또는 파일명의 번호(예: 0001_123가4567.jpg)에서 읽는다.
"""
import argparse
import csv
import re
from pathlib import Path

import cv2
import numpy as np

from lpr_py import Lpr, OnnxClassifier, OnnxSeq

PLATE_RE = re.compile(r"(\d{2,3}[가-힣]\d{4})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--csv", type=Path)
    a = ap.parse_args()
    if "lprnet" in a.model.name:
        lpr = Lpr(seq=OnnxSeq(a.model))
    else:
        lpr = Lpr(OnnxClassifier(a.model))
    files = sorted(a.images.glob("*.jpg"))
    rows, n_ok, n_found, ev_ok, ev_n, ts = [], 0, 0, 0, 0, []
    styles, truths = {}, {}
    lab = a.images / "labels.csv"
    if lab.exists():
        for r in csv.DictReader(open(lab, encoding="utf-8-sig")):
            styles[r["file"]] = r.get("style", "")
            truths[r["file"]] = r.get("plate", "")
    for f in files:
        m = PLATE_RE.search(f.stem)
        gt = truths.get(f.name) or (m.group(1) if m else "")
        img = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)
        r = lpr.recognize(img)
        ok = r["found"] and r["text"] == gt
        n_ok += ok
        n_found += r["found"]
        ts.append(r["t_total_ms"])
        st = styles.get(f.name)
        if st:
            ev_n += 1
            ev_ok += (st == "ev") == r["is_ev"]
        rows.append([f.name, gt, r["text"] if r["found"] else "", int(ok), f"{r['confidence']:.3f}", int(r["is_ev"]),
                     f"{r['t_preprocess_ms']:.2f}", f"{r['t_detect_ms']:.2f}", f"{r['t_segment_ms']:.2f}",
                     f"{r['t_classify_ms']:.2f}", f"{r['t_total_ms']:.2f}"])
    n = len(files)
    print(f"images {n}  exact {n_ok} ({100*n_ok/max(n,1):.1f}%)  found {n_found}  "
          f"avg {np.mean(ts):.2f} ms  p95 {np.percentile(ts,95):.2f} ms")
    if ev_n:
        print(f"EV/일반 판별 정확도 {100*ev_ok/ev_n:.1f}%")
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8-sig") as fp:
            w = csv.writer(fp)
            w.writerow(["file", "truth", "result", "match", "conf", "ev", "pre_ms", "detect_ms", "segment_ms", "classify_ms", "total_ms"])
            w.writerows(rows)


if __name__ == "__main__":
    main()
