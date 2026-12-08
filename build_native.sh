#!/bin/sh
# lpr-core 공유 라이브러리 빌드 (Linux/macOS, 검증·학습용)
set -e
cd "$(dirname "$0")/core"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
