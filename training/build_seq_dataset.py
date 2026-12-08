"""LPRNet(방식 B) 학습 데이터 만들기

합성 장면을 lpr-core(방식 B)로 처리해, 실행 시와 똑같이 잘린 번호판 이미지(128x32)와 정답 문자열을 저장한다.
검출된 번호판 중심이 정답 상자 안에 있을 때만 사용한다.
AI Hub 등 실제 사진은 --real <폴더> (labels.csv 또는 파일명에 번호)로 추가한다.

사용법: python build_seq_dataset.py --scenes 25000 --out ../dataset/seq.npz
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np

from build_char_dataset import iter_real
from classes import CLASS_INDEX
from lpr_py import Lpr
from synth import find_fonts, make_scene

MAX_LEN = 10


def encode(text: str) -> list[int]:
    return [CLASS_INDEX[ch] for ch in text]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=25000)
    ap.add_argument("--crop-ratio", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=3000)
    ap.add_argument("--real", type=Path)
    ap.add_argument("--out", type=Path, default=Path("../dataset/seq.npz"))
    a = ap.parse_args()
    rng = random.Random(a.seed)
    np.random.seed(a.seed)
    nc1 = 51
    lpr = Lpr(seq=lambda im: np.full((32, nc1), 1.0 / nc1, np.float32))
    fonts = find_fonts()
    X, Y, L = [], [], []

    def add(img_bgr, text, box=None):
        r = lpr.recognize(img_bgr)
        p = lpr.last_plate()
        if p is None:
            return False
        if box is not None:
            x, y, w, h = box
            px, py, pw, ph = r["plate"]
            cx, cy = px + pw / 2, py + ph / 2
            if not (x <= cx <= x + w and y <= cy <= y + h):
                return False
        lab = encode(text)
        X.append(p)
        Y.append(lab + [-1] * (MAX_LEN - len(lab)))
        L.append(len(lab))
        return True

    ok = 0
    for i in range(a.scenes):
        img, text, _, box = make_scene(rng, fonts, a.crop_ratio)
        ok += add(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR), text, box)
        if (i + 1) % 5000 == 0:
            print(f"{i + 1}/{a.scenes} usable {ok}", flush=True)
    print(f"synthetic usable {ok}/{a.scenes}")
    if a.real:
        okr = n = 0
        for p, t in iter_real(a.real):
            im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                continue
            n += 1
            h, w = im.shape[:2]
            if w > 640 or h > 480:
                s = min(640 / w, 480 / h)
                im = cv2.resize(im, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
            okr += add(im, t)
        print(f"real usable {okr}/{n}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, x=np.stack(X), y=np.array(Y, np.int16), l=np.array(L, np.int16))
    print("saved", a.out, len(X))


if __name__ == "__main__":
    main()
