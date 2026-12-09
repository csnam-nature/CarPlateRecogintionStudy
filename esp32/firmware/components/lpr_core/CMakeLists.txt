# lpr-core (C99, PC 모듈과 같은 소스)를 그대로 빌드
set(CORE_DIR ${CMAKE_CURRENT_LIST_DIR}/../../../../core)
idf_component_register(
    SRCS ${CORE_DIR}/src/lpr_core.c ${CORE_DIR}/src/lpr_classes.c ${CORE_DIR}/src/lpr_hog.c
    INCLUDE_DIRS ${CORE_DIR}/include)
target_compile_options(${COMPONENT_LIB} PRIVATE -O2 -Wno-unused-function -Wno-unused-variable -Wno-unused-but-set-variable)
