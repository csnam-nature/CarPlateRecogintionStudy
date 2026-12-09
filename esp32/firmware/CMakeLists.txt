# 차량번호판 인식 ESP32 펌웨어 (ESP32-CAM / ESP32-S3-CAM 공용, 대상 칩만 바꿔 빌드)
#   idf.py set-target esp32    → ESP32-CAM (AI-Thinker)
#   idf.py set-target esp32s3  → ESP32-S3-CAM (Freenove / ESP32-S3-EYE 핀 배치)
cmake_minimum_required(VERSION 3.16)

# 오프라인 빌드용: 컴포넌트 관리자 대신 로컬 폴더의 컴포넌트를 쓰려면 LPR_EXTRA_COMPONENTS 에 경로 목록 지정
if(DEFINED ENV{LPR_EXTRA_COMPONENTS})
    set(EXTRA_COMPONENT_DIRS $ENV{LPR_EXTRA_COMPONENTS})
endif()

include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(lpr_esp32)
