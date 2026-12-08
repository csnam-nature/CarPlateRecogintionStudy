"""합성 번호판 이미지 생성 (초기 학습·동작 검증용)

실제 번호판 서체와는 다르므로, AI Hub 등 실제 데이터 확보 후에는 실제 데이터로 재학습한다.
글꼴: 나눔 글꼴(OFL) - 학습 데이터 생성에만 사용하고 제품에 포함하지 않는다.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from classes import DIGITS, HANGUL

FONT_DIRS = [
    Path("/usr/share/fonts/truetype/nanum"),
    Path("C:/Windows/Fonts"),
]
FONT_NAMES = [
    "NanumGothicBold.ttf",
    "NanumSquareB.ttf",
    "NanumBarunGothicBold.ttf",
    "NanumSquareRoundB.ttf",
    "NanumGothic.ttf",
    "malgunbd.ttf",
]


def find_fonts() -> list[Path]:
    fonts = []
    for d in FONT_DIRS:
        for n in FONT_NAMES:
            p = d / n
            if p.exists():
                fonts.append(p)
    if not fonts:
        raise RuntimeError("한글 글꼴을 찾을 수 없습니다 (나눔 글꼴 또는 맑은 고딕 필요)")
    return fonts


# 번호판 바탕색 (RGB)
PLATE_STYLES = {
    "white": ((245, 245, 245), (20, 20, 20)),   # 일반 비사업용
    "ev": ((95, 170, 235), (15, 15, 25)),       # 전기차 (하늘색 계열)
    "yellow": ((240, 200, 40), (20, 20, 20)),   # 영업용
}


def random_plate_text(rng: random.Random) -> str:
    n_front = rng.choice([2, 3, 3])
    front = "".join(rng.choice(DIGITS) for _ in range(n_front))
    back = "".join(rng.choice(DIGITS) for _ in range(4))
    return front + rng.choice(HANGUL) + back


def render_glyph(ch: str, font_path: Path, size: int, condense: float) -> Image.Image:
    """글자 하나를 흰 바탕 검정 글씨로, 가로 압축(번호판 서체처럼 길쭉하게)"""
    font = ImageFont.truetype(str(font_path), size)
    l, t, r, b = font.getbbox(ch)
    img = Image.new("L", (r - l + 8, b - t + 8), 255)
    ImageDraw.Draw(img).text((4 - l, 4 - t), ch, font=font, fill=0)
    w = max(4, int(img.width * condense))
    return img.resize((w, img.height), Image.BILINEAR)


def render_plate(text: str, style: str, font_path: Path, rng: random.Random) -> Image.Image:
    """1줄 번호판 (비율 약 520:110)"""
    bg, fg = PLATE_STYLES[style]
    H = 110
    W = 520
    plate = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(plate)
    d.rectangle([2, 2, W - 3, H - 3], outline=(30, 30, 30), width=rng.randint(2, 6))
    # 볼트(나사) 구멍
    if rng.random() < 0.7:
        for bx in (rng.randint(14, 26), W - rng.randint(14, 26)):
            r_ = rng.randint(4, 8)
            by = H // 2 + rng.randint(-8, 8)
            col = tuple(int(v * rng.uniform(0.5, 0.9)) for v in bg)
            d.ellipse([bx - r_, by - r_, bx + r_, by + r_], fill=col, outline=(90, 90, 90))
    condense = rng.uniform(0.62, 0.8)
    glyphs = [render_glyph(c, font_path, 92, condense if c in DIGITS else condense * 1.05) for c in text]
    # 글자 높이를 번호판의 약 70%로
    target_h = int(H * rng.uniform(0.66, 0.74))
    glyphs = [g.resize((max(3, int(g.width * target_h / g.height)), target_h), Image.BILINEAR) for g in glyphs]
    gap = int(rng.uniform(0.07, 0.14) * target_h)
    # 한글 뒤 간격 (실제 번호판은 한글과 뒤 숫자 사이가 넓은 경우가 많음)
    hpos = next(i for i, ch in enumerate(text) if ch not in DIGITS)
    extra = int(rng.choice([0, 0.25, 0.5]) * target_h)
    total = sum(g.width for g in glyphs) + gap * (len(glyphs) - 1) + extra
    scale = min(1.0, (W - 50) / total)
    x = (W - total * scale) / 2
    y = (H - target_h * scale) / 2
    for gi, g in enumerate(glyphs):
        gw, gh = max(2, int(g.width * scale)), max(2, int(g.height * scale))
        g2 = g.resize((gw, gh), Image.BILINEAR)
        mask = Image.eval(g2, lambda v: 255 - v)
        plate.paste(Image.new("RGB", (gw, gh), fg), (int(x), int(y)), mask)
        x += gw + gap * scale
        if gi == hpos:
            x += extra * scale
    return plate


def random_background(rng: random.Random, w: int = 640, h: int = 480) -> Image.Image:
    base = np.zeros((h, w, 3), np.float32)
    c0 = np.array([rng.randint(30, 200) for _ in range(3)], np.float32)
    c1 = np.array([rng.randint(30, 200) for _ in range(3)], np.float32)
    t = np.linspace(0, 1, h)[:, None, None]
    base[:] = c0 * (1 - t) + c1 * t
    img = Image.fromarray(base.clip(0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    # 차량 차체/그릴/그림자 같은 사각형과 선
    for _ in range(rng.randint(4, 12)):
        x0, y0 = rng.randint(-50, w), rng.randint(-50, h)
        x1, y1 = x0 + rng.randint(20, 300), y0 + rng.randint(5, 150)
        col = tuple(rng.randint(0, 255) for _ in range(3))
        if rng.random() < 0.5:
            d.rectangle([x0, y0, x1, y1], fill=col)
        else:
            d.line([x0, y0, x1, y1], fill=col, width=rng.randint(1, 6))
    arr = np.asarray(img).astype(np.float32)
    arr += np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, 6, arr.shape)
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8))


def place_plate(bg: Image.Image, plate: Image.Image, rng: random.Random) -> tuple[Image.Image, tuple[int, int, int, int]]:
    pw = rng.randint(140, 300)
    ph = int(plate.height * pw / plate.width)
    p = plate.resize((pw, ph), Image.BILINEAR)
    angle = rng.uniform(-6, 6)
    pr = p.convert("RGBA").rotate(angle, resample=Image.BILINEAR, expand=True)
    x = rng.randint(10, bg.width - pr.width - 10)
    y = rng.randint(bg.height // 4, bg.height - pr.height - 10)
    out = bg.copy()
    out.paste(pr, (x, y), pr)
    if rng.random() < 0.6:
        out = out.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.2)))
    arr = np.asarray(out).astype(np.float32)
    arr = arr * rng.uniform(0.6, 1.2) + rng.uniform(-25, 25)
    arr += np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, rng.uniform(1, 6), arr.shape)
    out = Image.fromarray(arr.clip(0, 255).astype(np.uint8))
    return out, (x, y, pr.width, pr.height)


def crop_scene(plate: Image.Image, rng: random.Random):
    """번호판이 대부분을 차지하는 작은 사진 (실제 번호판 크롭 사진과 비슷하게)"""
    pw = rng.randint(130, 420)
    ph = int(plate.height * pw / plate.width)
    mx, my = int(pw * rng.uniform(0.03, 0.2)), int(ph * rng.uniform(0.2, 0.8))
    bg = random_background(rng, pw + 2 * mx, ph + 2 * my)
    p = plate.resize((pw, ph), Image.BILINEAR).convert("RGBA").rotate(rng.uniform(-4, 4), resample=Image.BILINEAR, expand=True)
    x, y = (bg.width - p.width) // 2 + rng.randint(-mx // 2, mx // 2 + 1), (bg.height - p.height) // 2
    bg.paste(p, (x, y), p)
    if rng.random() < 0.7:
        bg = bg.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.5)))
    arr = np.asarray(bg).astype(np.float32) * rng.uniform(0.6, 1.2) + rng.uniform(-25, 25)
    arr += np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, rng.uniform(1, 6), arr.shape)
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8)), (x, y, p.width, p.height)


def make_scene(rng: random.Random, fonts: list[Path], crop_ratio: float = 0.0):
    text = random_plate_text(rng)
    style = rng.choices(["white", "ev", "yellow"], weights=[6, 3, 1])[0]
    plate = render_plate(text, style, rng.choice(fonts), rng)
    if rng.random() < crop_ratio:
        img, box = crop_scene(plate, rng)
    else:
        img, box = place_plate(random_background(rng), plate, rng)
    return img, text, style, box
