"""폴더의 JPEG를 lpr-core + ONNX 분류기로 인식해 정확도/처리시간 측정 (PC 모듈과 같은 경로)

사용법: python evaluate.py --images ../dataset/synth_test --model ../models/char_cnn.onnx [--csv out.csv]
모델 파일명에 lprnet이 있으면 방식 B(LPRNet), .bin 이면 방식 C(HOG+SVM)로 평가한다.
정답은 labels.csv(file,plate) 또는 파일명의 번호(예: 0001_123가4567.jpg)에서 읽는다.
"""
import argparse
import csv
import re
from pathlib import Path

import cv2
import numpy as np

from lpr_py import HogClassifier, Lpr, OnnxClassifier, OnnxSeq

PLATE_RE = re.compile(r"(\d{2,3}[가-힣]\d{4})")


def make_preprocess(dw, dh):
    """kr-plate-detector 전처리를 960x960 대신 dw x dh 캔버스로 (32의 배수)."""
    from rtmdet_onnx import MEAN, STD

    def pre(img):
        h, w = img.shape[:2]
        r = min(dw / w, dh / h)
        nw, nh = int(round(w * r)), int(round(h * r))
        canvas = np.full((dh, dw, 3), 114, np.uint8)
        canvas[:nh, :nw] = cv2.resize(img, (nw, nh))
        x = (canvas.astype(np.float32) - MEAN) / STD
        return x.transpose(2, 0, 1)[None], r
    return pre


def crop_plate(img, box, max_w=640, max_h=480):
    """검출 박스를 여백을 두고 잘라 core가 '전체=번호판' 후보로 보도록 넘긴다."""
    x1, y1, x2, y2 = box[:4]
    w, h = x2 - x1, y2 - y1
    px, py = w * 0.08, h * 0.25
    H, W = img.shape[:2]
    x1, y1 = max(0, int(x1 - px)), max(0, int(y1 - py))
    x2, y2 = min(W, int(x2 + px)), min(H, int(y2 + py))
    if x2 - x1 < 8 or y2 - y1 < 4:
        return img
    c = img[y1:y2, x1:x2]
    s = min(max_w / c.shape[1], max_h / c.shape[0], max(1.0, 96 / c.shape[0]))
    if s != 1.0:  # 작은 번호판은 높이 96까지 키운다(core 최소 크기 32, 정규화 높이 64)
        interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_CUBIC
        c = cv2.resize(c, (max(32, int(c.shape[1] * s)), max(32, int(c.shape[0] * s))), interpolation=interp)
    return np.ascontiguousarray(c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--detector", type=Path, help="kr-plate-detector ONNX (지정 시 NN 검출 → 크롭 → core 인식)")
    ap.add_argument("--paddle", type=Path, help="방식 D: PaddleOCR 한국어 rec.onnx (위치는 --model 방식 B 또는 --detector로 찾음)")
    ap.add_argument("--paddle-dict", type=Path, help="PaddleOCR dict.txt")
    ap.add_argument("--det-size", default="960x960", help="검출 입력 WxH. 960x960(원본) 또는 640x480(입력 해상도, 동적 ONNX 필요)")
    a = ap.parse_args()
    det = None
    if a.detector:
        import sys
        import time
        sys.path.insert(0, str(Path(__file__).parent / "third_party"))
        from rtmdet_onnx import OnnxPlateDetector
        det = OnnxPlateDetector(str(a.detector), providers=["CPUExecutionProvider"])
        dw, dh = map(int, a.det_size.lower().split("x"))
        if (dw, dh) != (960, 960):
            det.preprocess = make_preprocess(dw, dh)
    det_ts, det_hit = [], 0
    pad = None
    if a.paddle:
        import time
        from paddle_rec import PaddleRec, crop_box
        pad = PaddleRec(a.paddle, a.paddle_dict)
        pad_ts = []
    if "lprnet" in a.model.name:
        lpr = Lpr(seq=OnnxSeq(a.model))
    elif a.model.suffix == ".bin":  # 방식 C: HOG + SVM (딥러닝 없음)
        lpr = Lpr(HogClassifier(a.model))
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
        if det is not None:
            t0 = time.perf_counter()
            boxes = det.detect(img)
            det_ts.append((time.perf_counter() - t0) * 1000)
            if boxes:
                det_hit += 1
                img = crop_plate(img, max(boxes, key=lambda b: b[4]))
        r = lpr.recognize(img)
        if det is not None:
            r["t_total_ms"] += det_ts[-1]
        if pad is not None:
            # 방식 D: 찾은 번호판 영역(없으면 전체)을 PaddleOCR로 읽는다
            t0 = time.perf_counter()
            px, py, pw, ph = r["plate"]
            crop = crop_box(img, px, py, pw, ph) if pw > 0 else img
            text, conf, raw = pad.read_plate(crop)
            pt = (time.perf_counter() - t0) * 1000
            pad_ts.append(pt)
            r.update(found=bool(text), text=text or raw, confidence=conf, t_classify_ms=pt)
            r["t_total_ms"] += pt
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
    if pad is not None:
        print(f"PaddleOCR 평균 {np.mean(pad_ts):.1f} ms (총 시간에 포함)")
    if det is not None:
        print(f"NN 검출: 검출 {det_hit}/{n}  평균 {np.mean(det_ts):.1f} ms (총 시간에 포함)")
    if ev_n:
        print(f"EV/일반 판별 정확도 {100*ev_ok/ev_n:.1f}%")
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8-sig") as fp:
            w = csv.writer(fp)
            w.writerow(["file", "truth", "result", "match", "conf", "ev", "pre_ms", "detect_ms", "segment_ms", "classify_ms", "total_ms"])
            w.writerows(rows)


if __name__ == "__main__":
    main()
