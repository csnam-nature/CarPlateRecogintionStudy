# 출처: https://huggingface.co/miraclenote78/kr-plate-detector (Apache-2.0), 원본 그대로 사용
# providers 기본값만 CPU 우선으로 사용하도록 호출 측에서 지정한다.
#!/usr/bin/env python
"""RTMDet v4 ONNX 실행기 — mmdet 없이 onnxruntime + numpy만으로 추론.

전처리: BGR → keep-ratio 리사이즈 → 960 패딩 → (x-mean)/std, NCHW
후처리: sigmoid → 문턱 → distance-point 디코드 → NMS → 원본 좌표 복원
필터: 크기 조건부 문턱 + 가로세로비 (v4 파이프라인과 동일 정책)
"""
import numpy as np
import cv2

SIZE = 960
STRIDES = (8, 16, 32)
MEAN = np.array([103.53, 116.28, 123.675], np.float32)   # BGR (bgr_to_rgb=False)
STD = np.array([57.375, 57.12, 58.395], np.float32)


class OnnxPlateDetector:
    def __init__(self, onnx_path, conf_large=0.25, conf_tiny=0.12,
                 tiny_frac=0.06, min_aspect=2.0, providers=None):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(
            onnx_path,
            providers=providers or ["CoreMLExecutionProvider", "CPUExecutionProvider"])
        self.conf_large, self.conf_tiny = conf_large, conf_tiny
        self.tiny_frac, self.min_aspect = tiny_frac, min_aspect

    def preprocess(self, img):
        h, w = img.shape[:2]
        r = min(SIZE / w, SIZE / h)
        nw, nh = int(round(w * r)), int(round(h * r))
        resized = cv2.resize(img, (nw, nh))
        canvas = np.full((SIZE, SIZE, 3), 114, np.uint8)
        canvas[:nh, :nw] = resized
        x = (canvas.astype(np.float32) - MEAN) / STD
        return x.transpose(2, 0, 1)[None], r

    def detect(self, img, score_thr=None):
        """반환: [[x1,y1,x2,y2,score], ...] (원본 좌표)"""
        W = img.shape[1]
        blob, r = self.preprocess(img)
        outs = self.sess.run(None, {"input": blob})
        cls_maps, box_maps = outs[:3], outs[3:]
        base_thr = score_thr if score_thr is not None else self.conf_tiny

        boxes, scores = [], []
        for cls, box, stride in zip(cls_maps, box_maps, STRIDES):
            score = 1.0 / (1.0 + np.exp(-cls[0, 0]))          # sigmoid, [H,W]
            ys, xs = np.where(score >= base_thr)
            if len(ys) == 0:
                continue
            s = score[ys, xs]
            d = box[0, :, ys, xs]                              # [N,4] (l,t,r,b)
            px, py = xs * stride, ys * stride                  # anchor point (offset 0)
            b = np.stack([px - d[:, 0], py - d[:, 1],
                          px + d[:, 2], py + d[:, 3]], axis=1) / r
            boxes.append(b); scores.append(s)
        if not boxes:
            return []
        boxes = np.concatenate(boxes); scores = np.concatenate(scores)

        keep = cv2.dnn.NMSBoxes(
            [[float(x1), float(y1), float(x2 - x1), float(y2 - y1)]
             for x1, y1, x2, y2 in boxes],
            scores.tolist(), base_thr, 0.6)
        out = []
        for i in np.array(keep).flatten():
            x1, y1, x2, y2 = boxes[i]; s = float(scores[i])
            bw, bh = x2 - x1, y2 - y1
            if bh <= 0 or bw / bh < self.min_aspect:
                continue                                       # 비율 필터
            th = self.conf_tiny if bw / W < self.tiny_frac else self.conf_large
            if s >= th:                                        # 크기 조건부 문턱
                out.append([float(x1), float(y1), float(x2), float(y2), s])
        return out
