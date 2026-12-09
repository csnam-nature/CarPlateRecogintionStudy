"""방식 D (PC 전용): PaddleOCR 한국어 인식 모델(PP-OCRv5 korean mobile rec, Apache-2.0)로 번호판 글자 읽기

번호판 위치는 lpr-core(방식 B 검출 경로) 또는 NN 검출기로 찾고, 원본 컬러 크롭을 PaddleOCR에 넣는다.
모델: https://huggingface.co/monkt/paddleocr-onnx  languages/korean/rec.onnx, dict.txt
  → models/paddle_korean_rec.onnx, models/paddle_korean_dict.txt 로 저장

입력 [1,3,48,W] (BGR, (x/255-0.5)/0.5), 출력 [1,T,C] 확률. C = 1(blank) + 사전 글자 수 (+ 공백 1)
"""
from __future__ import annotations

import re

import cv2
import numpy as np

from classes import CLASSES

PLATE_RE = re.compile(r"\d{2,3}[가-힣]\d{4}")
ALLOWED = set(CLASSES)


class PaddleRec:
    def __init__(self, model_path, dict_path, max_w=320):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        chars = [l.rstrip("\r\n") for l in open(dict_path, encoding="utf-8")]
        self.chars = ["<blank>"] + chars + [" "]
        self.max_w = max_w
        # 번호판 글자(숫자 + 번호판 한글 40자)와 blank만 허용하는 제한 디코딩.
        # 범용 OCR이라 '가'를 '기'나 '3'으로 읽는 경우가 많아, 후보를 번호판 글자로 좁힌다.
        self.allowed = np.array([0] + [i for i, c in enumerate(self.chars) if c in ALLOWED], np.int64)

    def read(self, crop_bgr: np.ndarray) -> tuple[str, float]:
        """크롭 → (원문, 평균 확률)"""
        h, w = crop_bgr.shape[:2]
        nw = int(np.clip(round(48 * w / max(h, 1)), 16, self.max_w))
        im = cv2.resize(crop_bgr, (nw, 48)).astype(np.float32)
        im = (im / 255.0 - 0.5) / 0.5
        x = im.transpose(2, 0, 1)[None]
        p = self.sess.run(None, {self.inp: x})[0][0]  # [T, C]
        sub = p[:, self.allowed]
        idx, prob = self.allowed[sub.argmax(1)], sub.max(1)
        out, ps, prev = [], [], -1
        for i, k in enumerate(idx):
            if k != prev and k != 0 and k < len(self.chars):
                out.append(self.chars[k])
                ps.append(prob[i])
            prev = k
        return "".join(out), float(np.mean(ps)) if ps else 0.0

    def read_plate(self, crop_bgr: np.ndarray) -> tuple[str, float, str]:
        """번호판 형식에 맞춘 결과: (번호 또는 "", 신뢰도, 원문)"""
        raw, conf = self.read(crop_bgr)
        clean = "".join(c for c in raw if c in ALLOWED)
        m = PLATE_RE.search(clean)
        return (m.group(0) if m else ""), conf, raw


def crop_box(img, x, y, w, h, padx=-0.10, pady=-0.20):
    """lpr-core의 번호판 영역은 좌우 w/8, 상하 h/5 여백을 포함하므로 조금 줄여서 글자 줄만 남긴다
    (실사진 55장: 여백 0 → 26장, -10%/-20% → 40장 정답)"""
    H, W = img.shape[:2]
    x0, y0 = max(0, int(x - w * padx)), max(0, int(y - h * pady))
    x1, y1 = min(W, int(x + w * (1 + padx))), min(H, int(y + h * (1 + pady)))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return img
    return img[y0:y1, x0:x1]
