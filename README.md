# 차량번호판 인식 모듈 3종 비교 (PC CPU / ESP32-CAM / ESP32-S3)

640×480 컬러 이미지에서 한국 차량번호판(일반·전기차)을 찾아 번호를 추출한다.
외부 서버나 API 없이 각 시스템 내부에서 모두 처리하며, 같은 알고리즘을 세 플랫폼에 올려 성능을 비교한다.

- 계획서: Claude 프로젝트의 "차량번호판 인식 모듈 3종 비교 개발 계획서 v2"
- 현재 단계: **2단계 방식 B (LPRNet, CNN + CTC)** 추가. 앱·콘솔에서 방식 A/B를 골라 비교할 수 있다.

## 구조

| 폴더 | 내용 |
|---|---|
| `core/` | **lpr-core** 공통 C 코드 (C99, 외부 의존성 없음). PC·ESP32 공용 |
| `pc/Lpr.Pc/` | PC CPU 모듈 (.NET 8 라이브러리, lpr-core DLL + ONNX Runtime) |
| `pc/Lpr.Pc.Cli/` | JPEG 폴더 일괄 인식·성능 측정 콘솔 (`lpr-bench`) |
| `app/LprApp/` | C# WinForms 앱 (영상 표출, 번호·처리시간 표시, CSV 저장) |
| `training/` | 합성 데이터 생성, 글자 분류기 학습·내보내기, 검증 스크립트 (Python) |
| `models/` | 방식 A 글자 분류기 (`char_cnn.onnx`, `char_cnn_int8.tflite`), 방식 B LPRNet (`lprnet.onnx`, `lprnet_int8.tflite`) |
| `dataset/samples/` | 동작 확인용 합성 번호판 사진 40장 (파일명 = 정답) |
| `esp32cam/`, `esp32s3/` | 3단계에서 구현 |

## 인식 흐름 (lpr-core)

1. 전처리: 컬러 → 흑백, 1/2 축소
2. 번호판 후보 검출: 세로 에지(Sobel) → 이진화 → 모폴로지 닫기(두 가지 크기) → 연결요소 → 비율·채움률 필터
3. 번호판 정규화: 기울기(±12°) 추정·보정, 높이 64px로 정규화
4. 글자 분할: 지역 평균 이진화 → 글자 띠 찾기 → 세로 투영 → 한글 자모 병합
5. 글자 분류: 32×32 글자 이미지를 플랫폼별 엔진으로 분류 (콜백)
   - PC: ONNX Runtime / ESP32-CAM: TFLite Micro / ESP32-S3: ESP-DL (3단계)
6. 형식 해석: `12가3456`(7자), `123가4567`(8자). 분할 가설(그대로/합치기/가장자리 제거) 중 신뢰도 최고 선택
7. 전기차 판별: 번호판 바탕색이 파란색 계열이면 전기차

### 방식 B (LPRNet)

4~6단계 대신, 정규화한 번호판에서 글자 영역을 잘라 128×32 흑백(글자=어두움)으로 만들고
LPRNet(CNN + CTC)이 시간축 32칸 × (50클래스 + blank) 확률을 출력한다. CTC 탐욕 디코딩과 형식 검사는
lpr-core(C)가 하므로 PC·ESP32에서 같다. 글자 분할이 없어 테두리·볼트·붙은 글자에 강하다.

- 구조: 논문(LPRNet, 2018) 기반 직접 구현, TFLite Micro / ESP-DL 지원 연산만 사용
- 크기: 약 25만 파라미터 (`--width 0.5` 경량판 약 6.5만, ESP32-CAM용)

모든 단계의 처리시간(마이크로초)을 결과에 담아 플랫폼 간 비교에 쓴다.

### 방식 C (HOG + SVM, 딥러닝 없음)

방식 A와 같은 글자 분할을 쓰고, 글자 분류만 고전 머신러닝으로 바꾼다. 32×32 글자에서
HOG(경사 방향 히스토그램, 324차원)와 8×8 축소 밝기(64차원)를 뽑아 클래스별 선형 점수(w·x+b)로 고른다.
곱셈·덧셈만 쓰고 모델이 78KB라 ESP32-CAM에서도 부담이 없다. 특징 계산은 C(`core/src/lpr_hog.c`) 하나로
학습과 추론에 같이 쓴다. 학습은 scikit-learn LinearSVC로 약 1분.

| 방식 | 합성 300장 | 실사진 55장 | 모델 크기 |
|---|---|---|---|
| A 분할+CNN | 82.7% | 29.1% | 100KB대 |
| B LPRNet | 96.7% | 60.0% | 289KB (int8) |
| C 분할+HOG+SVM | 81.0% | 27.3% | 78KB |

A와 C의 정확도는 거의 같다. 둘 다 글자 분할 단계에서 주로 틀리기 때문이다.

### 방식 D (PaddleOCR 한국어, PC 전용)

번호판 위치는 lpr-core(방식 B 경로, 또는 NN 검출기)로 찾고, 글자는 PaddleOCR의 한국어 인식 모델
(PP-OCRv5 korean mobile rec, **Apache-2.0**, 13MB)로 읽는다. 실제 한국어 글자로 학습한 범용 OCR이라
서체 차이에 강하다. 두 가지를 조정했다.
- 디코딩 후보를 숫자와 번호판 한글 40자로 제한 (범용 OCR이 '가'를 '기'·'3'으로 읽는 문제)
- lpr-core 번호판 영역에서 좌우 10%·상하 20%를 잘라 글자 줄만 넣기 (55장 중 26장 → 40장)

모델 받기: [paddleocr-onnx](https://huggingface.co/monkt/paddleocr-onnx/tree/main/languages/korean)의
`rec.onnx`, `dict.txt` → `models/paddle_korean_rec.onnx`, `models/paddle_korean_dict.txt` 로 이름을 바꿔 둔다
(용량 때문에 저장소에는 넣지 않음).

| 실사진 55장 | 고전 CV 검출 | NN 검출 |
|---|---|---|
| B LPRNet | 60.0% | 63.6% |
| **D PaddleOCR** | **72.7%** (C# 70.9%) | **80.0%** |

처리시간은 1장 약 10~20ms (NN 검출 사용 시 +50ms, 클라우드 CPU 기준).

### NN 번호판 검출기 (PC 전용, 선택)

공개 모델 [kr-plate-detector](https://huggingface.co/miraclenote78/kr-plate-detector)
(RTMDet-tiny, **Apache-2.0**, 한국 번호판 합성 데이터 학습)를 고전 CV 검출 대신 쓸 수 있다.
NN이 번호판 박스를 찾으면 여백을 두고 잘라 lpr-core에 넘기고, 못 찾으면 고전 CV 검출로 대체한다.
ESP32에는 무거워(약 2,200만 바이트) PC 비교용으로만 쓴다.

1. Hugging Face에서 `plate_kr_rtmdet_v4.onnx`를 받아 `models/`에 둔다 (용량이 커서 저장소에는 넣지 않음)
2. `python training/make_dynamic_detector.py models/plate_kr_rtmdet_v4.onnx`
   → `plate_kr_rtmdet_v4_dyn.onnx` (입력 크기 가변, 640×480으로 돌려 960×960보다 약 3배 빠름)
3. 앱에서 **검출**을 `NN (kr-plate)`로 고른다. CLI는 `--det=models/plate_kr_rtmdet_v4_dyn.onnx`

| 방식 B + 검출 | 합성 300장 (640×480 장면) | 실사진 55장 (번호판 크롭) | 처리시간* |
|---|---|---|---|
| 고전 CV | 96.7% | 60.0% | 약 5 ms |
| NN 960×960 | 98.7% | 61.8% | 약 120 ms |
| NN 640×480 (동적) | 97.3% | 61.8% (C# 63.6%) | 약 50~60 ms |

\* 클라우드 컨테이너 CPU 측정값. 실사진은 이미 번호판만 잘린 사진이라 검출기 효과를 보기 어렵다.
장면 사진(AI Hub)으로 다시 비교해야 한다.

## Windows에서 빌드·실행

필요: Visual Studio 2022 (".NET 데스크톱 개발" + "C++를 사용한 데스크톱 개발" 워크로드), .NET 8 SDK

PowerShell (저장소 폴더에서):

```powershell
git pull
.\build_native.bat                      # core\build\Release\lprcore.dll 생성
dotnet build LprStudy.sln -c Release
.\app\LprApp\bin\Release\net8.0-windows\LprApp.exe
```

> **Release 구성으로 빌드·실행하세요.** Visual Studio에서는 상단 구성 목록을 `Release`로 고릅니다
> (`Debug`로 실행하면 `bin\Debug` 폴더의 예전 파일이 실행될 수 있습니다). 실행 파일은 `bin\Release\...` 아래에 있습니다.
>
> **코드를 새로 받을 때마다 `.\build_native.bat`을 먼저 실행하세요.** C 코어(lprcore.dll)는 dotnet build로 다시
> 빌드되지 않습니다. 예전 dll이 남아 있으면 앱이 "lprcore 네이티브 라이브러리 버전이 다릅니다" 오류를 띄웁니다.
> PowerShell에서는 앞에 `.\`를 붙여야 실행됩니다 (명령 프롬프트 cmd에서는 `build_native.bat`).

- 앱에서 **입력**을 `JPEG 폴더` 또는 `PC 카메라`로 고르고 **시작**
- 파일명에 번호가 있으면(예: `0001_123가4567.jpg`) 정답과 자동 비교
- 콘솔 측정: `dotnet pc\Lpr.Pc.Cli\bin\Release\net8.0\lpr-bench.dll <폴더> [모델] [결과.csv] [--det=검출기.onnx]`

## ESP32 모듈 (3단계)

ESP32-CAM / ESP32-S3-CAM 펌웨어(방식 A/B/C, Wi-Fi HTTP API)와 빌드·플래시 방법은 [esp32/README.md](esp32/README.md).
PC 앱에서 모듈을 `ESP32 (Wi-Fi)`로 고르면 같은 사진으로 PC와 성능을 비교할 수 있다.

## 학습 (Python)

```bash
pip install -r training/requirements.txt
./build_native.sh                                   # Linux: core/build/liblprcore.so
cd training
python gen_classes_c.py                             # core/classes.txt 수정 시
python build_char_dataset.py --scenes 8000 --out ../dataset/chars.npz
python train_char_cnn.py --data ../dataset/chars.npz
python gen_plates.py --out ../dataset/synth_test --count 300 --seed 7
python evaluate.py --images ../dataset/synth_test --model ../models/char_cnn.onnx
# 방식 B (LPRNet)
python build_seq_dataset.py --scenes 25000 --out ../dataset/seq.npz
python train_lprnet.py --data ../dataset/seq.npz --epochs 25
python evaluate.py --images ../dataset/synth_test --model ../models/lprnet.onnx
# 방식 C (HOG+SVM, 딥러닝 없음)
python train_hog_svm.py --data ../dataset/chars.npz
python evaluate.py --images ../dataset/synth_test --model ../models/char_hog_svm.bin
# 방식 D (PaddleOCR 한국어, 위치는 --model 의 방식 B로 찾음)
python evaluate.py --images ../dataset/synth_test --model ../models/lprnet.onnx \
    --paddle ../models/paddle_korean_rec.onnx --paddle-dict ../models/paddle_korean_dict.txt
# NN 검출기와 비교
python evaluate.py --images ../dataset/synth_test --model ../models/lprnet.onnx \
    --detector ../models/plate_kr_rtmdet_v4_dyn.onnx --det-size 640x480
```

AI Hub 데이터를 받으면 `build_char_dataset.py --real <폴더>`로 실제 사진의 글자를 추가해 재학습한다
(`labels.csv`(file,plate) 또는 파일명에 번호 포함).

## 현재 한계

- 글자 분류기는 **나눔 글꼴로 만든 합성 데이터**로만 학습했다. 실제 번호판 서체·촬영 환경에서는 정확도가
  떨어질 수 있으며 AI Hub 데이터로 재학습이 필요하다.
- 2줄 번호판(구형·영업용 지역명 포함)과 영문 표기는 아직 지원하지 않는다 (다음 작업).

## 라이선스 정책

상용화를 전제로 MIT / Apache 2.0 / BSD 계열만 사용한다 (ONNX Runtime MIT, OpenCvSharp Apache 2.0,
TensorFlow Apache 2.0, kr-plate-detector Apache 2.0, PaddleOCR 한국어 모델 Apache 2.0). AGPL(Ultralytics YOLO, esp-detection)은 사용하지 않는다.
나눔 글꼴(OFL)은 학습 데이터 생성에만 쓰고 제품에 포함하지 않는다.
