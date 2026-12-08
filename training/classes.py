"""클래스 목록 (core/classes.txt와 동일 순서)"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_classes() -> list[str]:
    lines = (ROOT / "core" / "classes.txt").read_text(encoding="utf-8").splitlines()
    return [l.strip() for l in lines if l.strip() and not l.startswith("#")]


CLASSES = load_classes()
DIGITS = CLASSES[:10]
HANGUL = CLASSES[10:]
CLASS_INDEX = {c: i for i, c in enumerate(CLASSES)}
