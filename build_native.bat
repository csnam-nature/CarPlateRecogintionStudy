@echo off
rem lpr-core 네이티브 DLL 빌드 (Windows x64)
rem 필요: Visual Studio 2022 "C++를 사용한 데스크톱 개발" 워크로드 (CMake 포함)
rem "x64 Native Tools Command Prompt for VS 2022" 또는 일반 명령 프롬프트에서 실행
setlocal
cd /d %~dp0core
cmake -S . -B build -A x64 || goto :err
cmake --build build --config Release || goto :err
echo.
echo 완료: core\build\Release\lprcore.dll
exit /b 0
:err
echo 빌드 실패. CMake와 Visual Studio C++ 도구가 설치되어 있는지 확인하세요.
exit /b 1
