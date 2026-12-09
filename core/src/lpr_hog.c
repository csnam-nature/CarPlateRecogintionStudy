/* 방식 C: 딥러닝 없는 글자 분류 (HOG 특징 + 선형 SVM)
 *
 * 32x32 글자 이미지 → HOG(8x8 셀 4x4, 9방향, 2x2 블록 정규화 = 324) + 8x8 축소 밝기(64) = 388차원
 * → 클래스별 선형 점수 w·x + b → softmax 확률. 곱셈-덧셈만 쓰므로 ESP32에서도 가볍다
 * (모델 50 x 389 float = 약 78KB). 특징 계산은 training/hog_svm.py 와 똑같아야 한다.
 */
#include "lpr_core.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CS 32
#define CELL 8
#define NCELL (CS / CELL)        /* 4 */
#define NBIN 9
#define NBLK (NCELL - 1)         /* 3 */
#define HOG_DIM (NBLK * NBLK * 4 * NBIN) /* 324 */
#define PIX_DIM 64
#define FEAT_DIM (HOG_DIM + PIX_DIM)     /* 388 */

struct lpr_hog_model {
    int dim, nc;
    float scale;   /* softmax 온도 (점수 * scale) */
    float *w;      /* nc * dim */
    float *b;      /* nc */
};

void lpr_hog_features(const uint8_t *img, float *f)
{
    float cell[NCELL][NCELL][NBIN];
    int x, y, i, j, k, n = 0;
    memset(cell, 0, sizeof(cell));
    for (y = 0; y < CS; y++)
        for (x = 0; x < CS; x++) {
            float gx = (float)img[y * CS + (x < CS - 1 ? x + 1 : x)] - (float)img[y * CS + (x > 0 ? x - 1 : x)];
            float gy = (float)img[(y < CS - 1 ? y + 1 : y) * CS + x] - (float)img[(y > 0 ? y - 1 : y) * CS + x];
            float mag = sqrtf(gx * gx + gy * gy);
            float ang = atan2f(gy, gx) * (180.0f / 3.14159265f);
            int bin;
            if (ang < 0) ang += 180.0f;
            bin = (int)(ang / 20.0f);
            if (bin >= NBIN) bin = NBIN - 1;
            cell[y / CELL][x / CELL][bin] += mag;
        }
    for (i = 0; i < NBLK; i++)
        for (j = 0; j < NBLK; j++) {
            float ss = 1e-3f, inv;
            int s = n;
            for (y = 0; y < 2; y++)
                for (x = 0; x < 2; x++)
                    for (k = 0; k < NBIN; k++) {
                        float v = cell[i + y][j + x][k];
                        f[n++] = v;
                        ss += v * v;
                    }
            inv = 1.0f / sqrtf(ss);
            for (k = s; k < n; k++) f[k] *= inv;
        }
    for (i = 0; i < 8; i++)
        for (j = 0; j < 8; j++) {
            int sum = 0;
            for (y = 0; y < 4; y++)
                for (x = 0; x < 4; x++) sum += img[(i * 4 + y) * CS + j * 4 + x];
            f[n++] = (float)sum / (16.0f * 255.0f);
        }
}

int lpr_hog_feature_dim(void) { return FEAT_DIM; }

/* 바이너리 형식 (리틀엔디언): "HOG1", int32 dim, int32 nc, float32 scale, float32 w[nc*dim], float32 b[nc] */
lpr_hog_model *lpr_hog_load_mem(const void *data, size_t size)
{
    const uint8_t *p = (const uint8_t *)data;
    int32_t dim, nc;
    float scale;
    size_t need;
    lpr_hog_model *m;
    if (!data || size < 16 || memcmp(p, "HOG1", 4) != 0) return NULL;
    memcpy(&dim, p + 4, 4);
    memcpy(&nc, p + 8, 4);
    memcpy(&scale, p + 12, 4);
    if (dim != FEAT_DIM || nc <= 0 || nc > 256) return NULL;
    need = 16 + (size_t)nc * (size_t)(dim + 1) * sizeof(float);
    if (size < need) return NULL;
    m = (lpr_hog_model *)calloc(1, sizeof(*m));
    if (!m) return NULL;
    m->w = (float *)malloc((size_t)nc * dim * sizeof(float));
    m->b = (float *)malloc((size_t)nc * sizeof(float));
    if (!m->w || !m->b) { lpr_hog_free(m); return NULL; }
    m->dim = dim; m->nc = nc; m->scale = scale;
    memcpy(m->w, p + 16, (size_t)nc * dim * sizeof(float));
    memcpy(m->b, p + 16 + (size_t)nc * dim * sizeof(float), (size_t)nc * sizeof(float));
    return m;
}

lpr_hog_model *lpr_hog_load_file(const char *path)
{
    FILE *fp = fopen(path, "rb");
    long len;
    void *buf;
    lpr_hog_model *m = NULL;
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    len = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    buf = len > 0 ? malloc((size_t)len) : NULL;
    if (buf && fread(buf, 1, (size_t)len, fp) == (size_t)len) m = lpr_hog_load_mem(buf, (size_t)len);
    free(buf);
    fclose(fp);
    return m;
}

void lpr_hog_free(lpr_hog_model *m)
{
    if (!m) return;
    free(m->w);
    free(m->b);
    free(m);
}

int lpr_hog_num_classes(const lpr_hog_model *m) { return m ? m->nc : 0; }

int lpr_hog_classify(void *user, const uint8_t *chars, int n, float *probs, int num_classes)
{
    const lpr_hog_model *m = (const lpr_hog_model *)user;
    float f[FEAT_DIM];
    int i, c, k;
    if (!m || m->nc != num_classes) return -1;
    for (i = 0; i < n; i++) {
        float *pr = probs + (size_t)i * num_classes, mx = -1e30f, sum = 0;
        lpr_hog_features(chars + (size_t)i * CS * CS, f);
        for (c = 0; c < m->nc; c++) {
            const float *w = m->w + (size_t)c * m->dim;
            float s = m->b[c];
            for (k = 0; k < m->dim; k++) s += w[k] * f[k];
            pr[c] = s * m->scale;
            if (pr[c] > mx) mx = pr[c];
        }
        for (c = 0; c < m->nc; c++) { pr[c] = expf(pr[c] - mx); sum += pr[c]; }
        for (c = 0; c < m->nc; c++) pr[c] /= sum;
    }
    return 0;
}
