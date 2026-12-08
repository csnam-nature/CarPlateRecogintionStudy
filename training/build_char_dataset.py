"""글자 분류기 학습 데이터 만들기

두 가지 출처를 합친다.
 1) 글꼴 렌더링 글자 (lpr-core의 32x32 정규화 방식과 같게 맞춤)
 2) 합성 번호판 장면을 lpr-core로 처리해 실제 분할된 글자 (분할 결과 글자 수가 정답과 같을 때만)

AI Hub 데이터를 받으면 --real <폴더> 로 실제 사진(파일명 또는 labels.csv에 정답)을 추가한다.

사용법: python build_char_dataset.py --scenes 6000 --out ../dataset/chars.npz
"""
from __future__ import annotations

import argparse
import csv
import random
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from classes import CLASS_INDEX, CLASSES
from lpr_py import Lpr
from synth import find_fonts, make_scene, render_glyph

CHAR = 32
INNER = CHAR - 4
PLATE_RE = re.compile(r"(\d{2,3}[가-힣]\d{4})")


def normalize_like_core(mask: np.ndarray) -> np.ndarray:
    """글자 마스크(글자=1)를 lpr-core extract_char와 같은 방식으로 32x32에 맞춘다"""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.zeros((CHAR, CHAR), np.uint8)
    m = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
    h, w = m.shape
    s = INNER / max(h, w)
    dw, dh = max(1, int(w * s + 0.5)), max(1, int(h * s + 0.5))
    r = cv2.resize(m, (dw, dh), interpolation=cv2.INTER_AREA)
    out = np.zeros((CHAR, CHAR), np.float32)
    ox, oy = (CHAR - dw) // 2, (CHAR - dh) // 2
    out[oy:oy + dh, ox:ox + dw] = r
    return (out * 255 + 0.5).astype(np.uint8)


def rendered_samples(per_class: int, rng: random.Random):
    fonts = find_fonts()
    X, y = [], []
    for ci, ch in enumerate(CLASSES):
        for _ in range(per_class):
            g = render_glyph(ch, rng.choice(fonts), rng.randint(40, 90), rng.uniform(0.55, 0.95))
            a = 255 - np.asarray(g, np.float32)
            # 회전/전단/두께/흐림/잡음
            h, w = a.shape
            M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-5, 5), 1.0)
            M[0, 1] += rng.uniform(-0.12, 0.12)
            a = cv2.warpAffine(a, M, (w, h), borderValue=0)
            # 저해상도 번호판처럼 작게 만들었다가 이진화
            sh = rng.randint(14, 40)
            small = cv2.resize(a, (max(4, int(w * sh / h)), sh), interpolation=cv2.INTER_AREA)
            small = cv2.GaussianBlur(small, (3, 3), rng.uniform(0.1, 1.0))
            small += np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, rng.uniform(0, 25), small.shape)
            k = rng.random()
            thr = 128 + rng.uniform(-40, 40)
            mask = (small > thr).astype(np.uint8)
            if k < 0.15:
                mask = cv2.dilate(mask, np.ones((2, 2), np.uint8))
            elif k < 0.3:
                mask = cv2.erode(mask, np.ones((2, 1), np.uint8))
            # 가끔 위/아래/옆 잘림
            if rng.random() < 0.1:
                cut = rng.randint(1, max(1, mask.shape[0] // 8))
                mask = mask[cut:] if rng.random() < 0.5 else mask[:-cut]
            X.append(normalize_like_core(mask))
            y.append(ci)
    return X, y


def core_samples(lpr: Lpr, images, labels):
    X, y = [], []
    ok = 0
    for img, text in zip(images, labels):
        res = lpr.recognize(img)
        if res["num_chars"] != len(text):
            continue
        ch = lpr.last_chars()
        for c, t in zip(ch, text):
            X.append(c)
            y.append(CLASS_INDEX[t])
        ok += 1
    return X, y, ok


def iter_real(folder: Path):
    """AI Hub 등 실제 사진: labels.csv(file,plate) 또는 파일명에 번호 포함"""
    lab = folder / "labels.csv"
    if lab.exists():
        for r in csv.DictReader(open(lab, encoding="utf-8-sig")):
            yield folder / r["file"], r["plate"]
    else:
        for p in sorted(folder.rglob("*.jpg")):
            m = PLATE_RE.search(p.stem)
            if m:
                yield p, m.group(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=6000)
    ap.add_argument("--per-class", type=int, default=400)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--real", type=Path, help="실제 번호판 사진 폴더 (선택)")
    ap.add_argument("--model", type=Path, help="기존 ONNX 분류기 (있으면 분할 가설 선택 정확도 향상)")
    ap.add_argument("--out", type=Path, default=Path("../dataset/chars.npz"))
    a = ap.parse_args()
    rng = random.Random(a.seed)
    np.random.seed(a.seed)

    X, y = rendered_samples(a.per_class, rng)
    print("rendered:", len(X))

    if a.model:
        from lpr_py import OnnxClassifier
        clf = OnnxClassifier(a.model)
    else:
        n = len(CLASSES)
        clf = lambda ch: np.full((len(ch), n), 1.0 / n, np.float32)  # noqa: E731
    lpr = Lpr(clf)

    fonts = find_fonts()
    imgs, texts = [], []
    for _ in range(a.scenes):
        img, text, _, _ = make_scene(rng, fonts)
        imgs.append(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR))
        texts.append(text)
    Xc, yc, ok = core_samples(lpr, imgs, texts)
    print(f"synthetic scenes: {ok}/{a.scenes} usable, chars {len(Xc)}")
    X += Xc
    y += yc

    if a.real:
        imgs, texts = [], []
        for p, t in iter_real(a.real):
            im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                continue
            if im.shape[1] > 640 or im.shape[0] > 480:
                s = min(640 / im.shape[1], 480 / im.shape[0])
                im = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
            imgs.append(im)
            texts.append(t)
        Xr, yr, ok = core_samples(lpr, imgs, texts)
        print(f"real images: {ok}/{len(imgs)} usable, chars {len(Xr)}")
        X += Xr
        y += yr

    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, x=np.stack(X), y=np.array(y, np.int16))
    print("saved", a.out, len(X))


if __name__ == "__main__":
    main()
