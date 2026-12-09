# ESP32 모듈 (3단계) — ESP32-CAM / ESP32-S3-CAM

`esp32/firmware` 는 두 보드 공용 ESP-IDF 프로젝트다. 칩(target)만 바꿔서 빌드하면 각각의 펌웨어가 나온다.
인식 코드는 PC 모듈과 **같은 lpr-core(C)** 를 그대로 쓰고, 신경망은 TensorFlow Lite Micro + ESP-NN으로 돌린다.

| | ESP32-CAM | ESP32-S3-CAM |
|---|---|---|
| 칩 | ESP32-D0WD 240MHz, PSRAM 4MB | ESP32-S3 240MHz, PSRAM 8MB(Octal) |
| 카메라 핀 | AI-Thinker | ESP32-S3-EYE / Freenove ESP32-S3 WROOM CAM |
| 신경망 가속 | ESP-NN (ESP32 최적화) | ESP-NN (S3 벡터 명령) |

## 지원 방식

| 방식 | 엔진 | 모델 (펌웨어에 포함) |
|---|---|---|
| A 분할+CNN | TFLM int8 | `models/char_cnn_int8.tflite` |
| **B LPRNet** (기본) | TFLM int8 | `models/lprnet_int8.tflite` (작업 메모리 약 180KB) |
| C 분할+HOG+SVM | 순수 C (딥러닝 없음) | `models/char_hog_svm.bin` |

D(PaddleOCR)는 모델이 13MB라 PC 전용이다. 클라우드에서 TFLM으로 같은 int8 모델을 돌려 본 결과
실사진 55장 정확도는 PC와 같다(B 33/55, A 17/55). 실제 처리시간은 보드에서 측정해야 한다.

## HTTP API (Wi-Fi)

| 주소 | 내용 |
|---|---|
| `GET /info` | 모듈 이름, lpr-core 버전, 카메라 유무, 남은 메모리 |
| `POST /recognize?method=B` | 본문 = JPEG(640×480 이하) → 결과 JSON |
| `GET /recognize_cam?method=B` | 보드 카메라로 찍어 인식 → 결과 JSON (사진은 `/last.jpg`) |
| `GET /capture` | 카메라 사진만 |

결과 JSON에는 번호, 신뢰도, 전기차 여부, 번호판 위치, **JPEG 디코딩 시간(t_decode_ms)**, 단계별 시간, 남은 메모리가 들어 있다.

## Windows에서 빌드·플래시

1. [ESP-IDF Windows 설치 프로그램](https://dl.espressif.com/dl/esp-idf/)으로 **ESP-IDF v5.4** 설치
2. 시작 메뉴의 **ESP-IDF 5.4 PowerShell** 을 연다
3. 아래를 실행 (COM 포트는 장치 관리자에서 확인)

```powershell
cd D:\04_Study\자동차번호판\02_Claude\CarPlateRecogintionStudy\esp32\firmware

# ESP32-CAM
idf.py -B build-esp32 -D SDKCONFIG=build-esp32/sdkconfig set-target esp32
idf.py -B build-esp32 -D SDKCONFIG=build-esp32/sdkconfig menuconfig      # "LPR 번호판 인식 설정"에서 Wi-Fi 입력
idf.py -B build-esp32 -D SDKCONFIG=build-esp32/sdkconfig -p COM5 flash monitor

# ESP32-S3-CAM
idf.py -B build-esp32s3 -D SDKCONFIG=build-esp32s3/sdkconfig set-target esp32s3
idf.py -B build-esp32s3 -D SDKCONFIG=build-esp32s3/sdkconfig menuconfig
idf.py -B build-esp32s3 -D SDKCONFIG=build-esp32s3/sdkconfig -p COM6 flash monitor
```

- 처음 빌드할 때 카메라·TFLM·ESP-NN·JPEG 컴포넌트를 컴포넌트 관리자가 자동으로 받는다 (모두 Apache-2.0).
- 빌드는 기본으로 **성능 최적화(Release)** 설정이다 (`CONFIG_COMPILER_OPTIMIZATION_PERF`).
- ESP32-CAM은 USB-시리얼 어댑터로 연결하고, 플래시할 때 IO0을 GND에 연결한 채 리셋한다.
- Wi-Fi SSID를 비워 두면 ESP32가 직접 AP `LPR-ESP32`(비밀번호 `lpr12345`)를 열고 주소는 `192.168.4.1` 이다.
- 부팅 로그에 접속 주소와 모델 준비 결과(`arena 사용 ...`)가 나온다.
- S3 보드가 Quad PSRAM(2MB 등)이면 menuconfig → Component config → ESP PSRAM 에서 Quad 모드로 바꾼다.

## PC 앱에서 비교

앱 상단 **모듈**을 `ESP32 (Wi-Fi)`로 고르고 **ESP32 주소**(예: `192.168.4.1`)를 넣는다.
- 입력 `JPEG 폴더`: PC가 사진을 JPEG로 보내고 ESP32가 인식 (같은 사진으로 PC와 비교)
- 입력 `ESP32 카메라`: 보드 카메라로 찍어 보드에서 인식, 사진과 결과를 받아 표시
- 목록에 **디코딩**(보드 안 JPEG 디코딩)과 **왕복**(전송+디코딩+인식) 시간이 추가로 나온다

콘솔 측정: `python training\esp32_bench.py --host 192.168.4.1 --images D:\Plate_images --method B --csv esp32_B.csv`
