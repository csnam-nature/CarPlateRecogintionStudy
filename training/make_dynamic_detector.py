"""kr-plate-detector ONNX(입력 960x960 고정)를 입력 크기 가변 모델로 바꾼다.

사용법: python make_dynamic_detector.py ../models/plate_kr_rtmdet_v4.onnx
결과: ../models/plate_kr_rtmdet_v4_dyn.onnx
가중치는 그대로이고 입력/출력 shape 표기만 바꾼다. RTMDet은 완전 합성곱이라 32의 배수 크기면 동작한다.
640x480 입력으로 돌리면 960x960 대비 약 3배 빠르다 (정확도는 README 표 참고).
"""
import sys
from pathlib import Path

import onnx


def main():
    src = Path(sys.argv[1])
    m = onnx.load(str(src))
    d = m.graph.input[0].type.tensor_type.shape.dim
    d[2].dim_param, d[3].dim_param = "H", "W"
    for o in m.graph.output:
        od = o.type.tensor_type.shape.dim
        od[2].dim_param, od[3].dim_param = f"{o.name}_h", f"{o.name}_w"
    del m.graph.value_info[:]
    dst = src.with_name(src.stem + "_dyn.onnx")
    onnx.save(m, str(dst))
    print("saved", dst)


if __name__ == "__main__":
    main()
