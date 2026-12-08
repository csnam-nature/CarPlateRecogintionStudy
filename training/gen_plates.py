"""합성 번호판 장면(640x480 JPEG) 생성

사용법: python gen_plates.py --out ../dataset/synth_test --count 300 --seed 1
파일명에 정답 번호를 넣는다: 0001_123가4567.jpg  (앱이 파일명으로 정답 비교)
"""
import argparse
import csv
import random
from pathlib import Path

from synth import find_fonts, make_scene


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../dataset/synth_test")
    ap.add_argument("--count", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    fonts = find_fonts()
    with open(out / "labels.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["file", "plate", "style", "x", "y", "w", "h"])
        for i in range(a.count):
            img, text, style, box = make_scene(rng, fonts)
            name = f"{i:04d}_{text}.jpg"
            img.save(out / name, quality=rng.randint(70, 95))
            w.writerow([name, text, style, *box])
    print(f"{a.count} images -> {out}")


if __name__ == "__main__":
    main()
