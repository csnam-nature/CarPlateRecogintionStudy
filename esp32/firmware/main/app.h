/* 번호판 인식 펌웨어 공통 선언 */
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include "lpr_core.h"

#ifdef __cplusplus
extern "C" {
#endif

#define LPR_IMG_W 640
#define LPR_IMG_H 480

/* ---- Wi-Fi (wifi.c) ---- */
void wifi_start(void);
const char *wifi_ip(void);

/* ---- 카메라 (camera.c) ---- */
bool camera_init(void);
bool camera_ok(void);
/* JPEG 프레임 1장. 사용 후 camera_release() */
const uint8_t *camera_grab(size_t *len);
void camera_release(void);

/* ---- TFLM (tflm_runner.cc) ---- */
typedef struct tflm_model tflm_model;
tflm_model *tflm_create(const uint8_t *model, size_t arena_bytes);
size_t tflm_arena_used(const tflm_model *m);
int tflm_classify(void *user, const uint8_t *chars, int n, float *probs, int num_classes); /* 방식 A */
int tflm_seq(void *user, const uint8_t *plate, float *probs, int max_t, int num_classes_with_blank); /* 방식 B */

/* ---- 인식 (main.c) ---- */
typedef struct {
    lpr_result r;
    char method;
    int width, height;
    int64_t t_decode_us;
} recog_out;

/* JPEG → 디코딩 → 인식. method = 'A','B','C' (0이면 기본값). 성공 0 */
int recognize_jpeg(const uint8_t *jpg, size_t len, char method, recog_out *out);
char default_method(void);
const char *module_name(void);

/* ---- HTTP (http_api.c) ---- */
void http_start(void);

#ifdef __cplusplus
}
#endif
