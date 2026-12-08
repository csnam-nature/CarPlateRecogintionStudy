/*
 * lpr_core.h - 차량번호판 인식 공통 C 코어 (PC / ESP32-CAM / ESP32-S3 공용)
 *
 * 흐름: 컬러 이미지 -> 흑백/잡음 제거 -> 에지 기반 번호판 후보 검출
 *       -> 기울기 보정 -> 이진화 -> 글자 분할 -> 글자 분류(플랫폼별 콜백)
 *       -> 형식 검사(12가3456 / 123가4567) -> 전기차 판별(파란 바탕)
 *
 * 글자 분류는 플랫폼마다 추론 엔진이 다르므로 콜백으로 분리한다.
 *   PC        : ONNX Runtime (C#)
 *   ESP32-CAM : TensorFlow Lite Micro
 *   ESP32-S3  : ESP-DL / TensorFlow Lite Micro
 */
#ifndef LPR_CORE_H
#define LPR_CORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && defined(LPR_BUILD_DLL)
#define LPR_API __declspec(dllexport)
#elif defined(_WIN32) && defined(LPR_USE_DLL)
#define LPR_API __declspec(dllimport)
#else
#define LPR_API
#endif

#define LPR_VERSION "0.3.0"

/* 글자 분류기 입력 크기 (흑백, 0~255, 글자=흰색 255, 배경=검정 0) */
#define LPR_CHAR_SIZE 32
#define LPR_MAX_CHARS 10
#define LPR_MAX_TEXT 48 /* UTF-8 */

/* 방식 B (LPRNet 등 시퀀스 인식기) 입력: 번호판 흑백 128x32, 글자=어두움, 배경=밝음 */
#define LPR_SEQ_W 128
#define LPR_SEQ_H 32
#define LPR_SEQ_MAX_T 64

typedef enum {
    LPR_METHOD_SEGMENT = 0, /* 방식 A: 글자 분할 + 글자 분류 */
    LPR_METHOD_SEQUENCE = 1 /* 방식 B: 번호판 통째로 시퀀스 인식 (CTC) */
} lpr_method;

typedef enum {
    LPR_FMT_GRAY8 = 0,
    LPR_FMT_BGR24 = 1, /* OpenCV / Windows 기본 */
    LPR_FMT_RGB24 = 2,
    LPR_FMT_RGB565 = 3 /* ESP32 카메라 (리틀엔디언) */
} lpr_format;

typedef struct {
    const uint8_t *data;
    int width;
    int height;
    int stride; /* 한 줄의 바이트 수. 0이면 자동 계산 */
    int format; /* lpr_format */
} lpr_image;

typedef struct {
    int x, y, w, h;
} lpr_rect;

/*
 * 글자 분류 콜백.
 *  chars : n * LPR_CHAR_SIZE * LPR_CHAR_SIZE 바이트 (글자별 32x32 흑백)
 *  probs : n * num_classes 개의 확률(또는 점수)을 채운다
 *  반환  : 0 = 성공
 */
typedef int (*lpr_classify_fn)(void *user, const uint8_t *chars, int n,
                               float *probs, int num_classes);

/*
 * 방식 B 시퀀스 인식 콜백.
 *  plate : LPR_SEQ_H * LPR_SEQ_W 바이트 흑백 번호판
 *  probs : T * (num_classes + 1) 확률을 채운다. 마지막 열 = CTC blank
 *  반환  : T (1 ~ max_t), 음수 = 오류
 */
typedef int (*lpr_seq_fn)(void *user, const uint8_t *plate, float *probs, int max_t, int num_classes_with_blank);

/* 마이크로초 단위 현재 시각 (플랫폼 제공, NULL이면 시간 측정 안 함) */
typedef int64_t (*lpr_now_us_fn)(void);

typedef struct {
    int max_width;            /* 처리할 최대 입력 크기 (기본 640) */
    int max_height;           /* (기본 480) */
    int max_candidates;       /* 검사할 번호판 후보 수 (기본 6) */
    float min_confidence;     /* 이 값보다 낮으면 found=0 (기본 0.30) */
    lpr_classify_fn classify; /* 방식 A에 필수 */
    void *classify_user;
    lpr_now_us_fn now_us;     /* 선택 */
    int method;               /* lpr_method (기본 A) */
    lpr_seq_fn seq;           /* 방식 B에 필수 */
    void *seq_user;
} lpr_config;

typedef struct {
    int found;                 /* 1 = 형식에 맞는 번호판 인식 */
    char text[LPR_MAX_TEXT];   /* UTF-8, 예: "123가4567" */
    float confidence;          /* 글자 확률 평균 (0~1) */
    int is_ev;                 /* 1 = 전기차(파란 바탕) 번호판 */
    lpr_rect plate;            /* 입력 이미지 좌표 */
    int num_chars;
    lpr_rect chars[LPR_MAX_CHARS]; /* 번호판 크롭 좌표 기준 */
    int num_candidates;        /* 검출된 후보 수 */
    /* 단계별 처리시간 (마이크로초) */
    int64_t t_preprocess_us;
    int64_t t_detect_us;
    int64_t t_segment_us;
    int64_t t_classify_us;
    int64_t t_total_us;
} lpr_result;

typedef struct lpr_ctx lpr_ctx;

LPR_API void lpr_default_config(lpr_config *cfg);
LPR_API lpr_ctx *lpr_create(const lpr_config *cfg);
LPR_API void lpr_destroy(lpr_ctx *ctx);

/* 0 = 정상 처리(번호판 유무는 result->found), 음수 = 오류 */
LPR_API int lpr_recognize(lpr_ctx *ctx, const lpr_image *img, lpr_result *result);

/* 분류 클래스 정보 */
LPR_API int lpr_num_classes(void);
LPR_API const char *lpr_class_label(int idx); /* UTF-8 */
LPR_API int lpr_class_is_digit(int idx);

/* 디버그/학습용: 마지막 처리의 글자 이미지 (n*32*32) */
LPR_API int lpr_last_chars(lpr_ctx *ctx, const uint8_t **chars);

/* 디버그/학습용: 마지막으로 고른 번호판의 방식 B 입력 이미지 (LPR_SEQ_H*LPR_SEQ_W). 없으면 0 */
LPR_API int lpr_last_plate(lpr_ctx *ctx, const uint8_t **plate);

LPR_API const char *lpr_version(void);

/* 메모리 할당 함수 교체 (ESP32에서 PSRAM 사용 시). 생성 전에 호출 */
typedef void *(*lpr_malloc_fn)(size_t size);
typedef void (*lpr_free_fn)(void *p);
LPR_API void lpr_set_allocator(lpr_malloc_fn m, lpr_free_fn f);

/* ---- 방식 C: 딥러닝 없는 글자 분류기 (HOG 특징 + 선형 SVM, lpr_hog.c) ----
   방식 A와 같은 분할 경로를 쓰고 분류만 바꾼다. 사용 예:
     lpr_hog_model *m = lpr_hog_load_file("models/char_hog_svm.bin");
     cfg.method = LPR_METHOD_SEGMENT; cfg.classify = lpr_hog_classify; cfg.classify_user = m; */
typedef struct lpr_hog_model lpr_hog_model;
LPR_API lpr_hog_model *lpr_hog_load_mem(const void *data, size_t size);
LPR_API lpr_hog_model *lpr_hog_load_file(const char *path);
LPR_API void lpr_hog_free(lpr_hog_model *m);
LPR_API int lpr_hog_num_classes(const lpr_hog_model *m);
LPR_API int lpr_hog_feature_dim(void);
/* 32x32 글자 1장 → 특징 lpr_hog_feature_dim()개 (학습 스크립트와 결과 비교용) */
LPR_API void lpr_hog_features(const uint8_t *img, float *features);
/* lpr_classify_fn 과 같은 형식. user = lpr_hog_model* */
LPR_API int lpr_hog_classify(void *user, const uint8_t *chars, int n, float *probs, int num_classes);

#ifdef __cplusplus
}
#endif
#endif /* LPR_CORE_H */
