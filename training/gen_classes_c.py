"""core/classes.txt -> core/src/lpr_classes.c 생성"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_classes():
    lines = (ROOT / "core" / "classes.txt").read_text(encoding="utf-8").splitlines()
    return [l.strip() for l in lines if l.strip() and not l.startswith("#")]


def main():
    classes = load_classes()
    body = ",\n".join(f'    "{c}"' for c in classes)
    src = (
        "/* 자동 생성 파일: training/gen_classes_c.py (원본 core/classes.txt) */\n"
        "/* UTF-8 */\n"
        f"const char *const lpr_class_labels[] = {{\n{body}\n}};\n"
        f"const int lpr_class_count = {len(classes)};\n"
    )
    (ROOT / "core" / "src" / "lpr_classes.c").write_text(src, encoding="utf-8")
    print(f"{len(classes)} classes written")


if __name__ == "__main__":
    main()
