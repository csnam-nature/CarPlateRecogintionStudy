/*
 * lpr_core.c - 번호판 인식 공통 파이프라인 (C99, 외부 의존성 없음)
 *
 * PC(Windows/Linux), ESP32, ESP32-S3에서 같은 코드로 빌드한다.
 * 동적 메모리는 lpr_create()에서만 할당하고 lpr_recognize()에서는 할당하지 않는다.
 */
#include "lpr_core.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef LPR_DEBUG
#include <stdio.h>
#define DBG(...) fprintf(stderr, __VA_ARGS__)
static void dbg_dump(const uint8_t *p, int w, int h, int stride, int scale, const char *name)
{
    FILE *f = fopen(name, "wb");
    int x, y;
    if (!f) return;
    fprintf(f, "P5 %d %d 255\n", w, h);
    for (y = 0; y < h; y++) for (x = 0; x < w; x++) fputc(p[y * stride + x] * scale, f);
    fclose(f);
}
#define DUMP(...) dbg_dump(__VA_ARGS__)
#else
#define DBG(...) ((void)0)
#define DUMP(...) ((void)0)
#endif

/* ---- 내부 상수 ------------------------------------------------------- */

#define PLATE_H 64        /* 정규화한 번호판 높이 */
#define PLATE_MAX_W 320   /* 정규화한 번호판 최대 너비 */
#define MAX_LABELS 4096   /* 연결요소 최대 개수 */
#define MAX_SEGS 32
#define MAX_CANDS 16
#define NUM_DIGITS 10

extern const char *const lpr_class_labels[];
extern const int lpr_class_count;

static lpr_malloc_fn g_malloc = malloc;
static lpr_free_fn g_free = free;

void lpr_set_allocator(lpr_malloc_fn m, lpr_free_fn f)
{
    g_malloc = m ? m : malloc;
    g_free = f ? f : free;
}

typedef struct {
    int x0, y0, x1, y1; /* 포함 범위 */
    int count;
} comp_box;

typedef struct {
    lpr_rect r; /* 원본 해상도 좌표 */
    float score;
} candidate;

typedef struct {
    int x0, x1; /* 열 범위 (포함) */
    int y0, y1; /* 행 범위 (포함) */
} seg;

struct lpr_ctx {
    lpr_config cfg;
    int max_w, max_h;
    /* 원본 해상도 흑백 */
    uint8_t *gray;
    /* 1/2 해상도 작업 버퍼 */
    uint8_t *small, *edge, *bin, *tmp;
    uint16_t *labels;
    uint16_t parent[MAX_LABELS];
    comp_box boxes[MAX_LABELS];
    uint16_t remap[MAX_LABELS];
    int skew_hist[512];
    /* 정규화한 번호판 */
    uint8_t plate[PLATE_H * PLATE_MAX_W];
    uint8_t plate_bin[PLATE_H * PLATE_MAX_W];
    int32_t integ[(PLATE_H + 1) * (PLATE_MAX_W + 1)];
    int plate_w;
    /* 글자 이미지와 확률 */
    uint8_t chars[LPR_MAX_CHARS * LPR_CHAR_SIZE * LPR_CHAR_SIZE];
    uint8_t best_chars[LPR_MAX_CHARS * LPR_CHAR_SIZE * LPR_CHAR_SIZE];
    int best_nchars;
    float *probs;
    /* 방식 B */
    uint8_t seq_img[LPR_SEQ_H * LPR_SEQ_W];
    uint8_t best_seq_img[LPR_SEQ_H * LPR_SEQ_W];
    int has_best_seq;
    float *seq_probs;
};

/* ---- 공통 유틸 ------------------------------------------------------- */

static int64_t now_us(const lpr_ctx *c)
{
    return c->cfg.now_us ? c->cfg.now_us() : 0;
}

static int clampi(int v, int lo, int hi)
{
    return v < lo ? lo : (v > hi ? hi : v);
}

const char *lpr_version(void) { return LPR_VERSION; }
int lpr_num_classes(void) { return lpr_class_count; }

const char *lpr_class_label(int idx)
{
    if (idx < 0 || idx >= lpr_class_count) return "?";
    return lpr_class_labels[idx];
}

int lpr_class_is_digit(int idx) { return idx >= 0 && idx < NUM_DIGITS; }

void lpr_default_config(lpr_config *cfg)
{
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_width = 640;
    cfg->max_height = 480;
    cfg->max_candidates = 6;
    cfg->min_confidence = 0.30f;
}

lpr_ctx *lpr_create(const lpr_config *cfg)
{
    lpr_ctx *c;
    size_t full, half;
    if (!cfg) return NULL;
    if (cfg->method == LPR_METHOD_SEQUENCE ? !cfg->seq : !cfg->classify) return NULL;
    c = (lpr_ctx *)g_malloc(sizeof(lpr_ctx));
    if (!c) return NULL;
    memset(c, 0, sizeof(*c));
    c->cfg = *cfg;
    c->max_w = cfg->max_width > 0 ? cfg->max_width : 640;
    c->max_h = cfg->max_height > 0 ? cfg->max_height : 480;
    if (c->cfg.max_candidates <= 0) c->cfg.max_candidates = 6;
    if (c->cfg.max_candidates > MAX_CANDS) c->cfg.max_candidates = MAX_CANDS;
    full = (size_t)c->max_w * c->max_h;
    half = (size_t)(c->max_w / 2) * (c->max_h / 2);
    c->gray = (uint8_t *)g_malloc(full);
    c->small = (uint8_t *)g_malloc(half);
    c->edge = (uint8_t *)g_malloc(half);
    c->bin = (uint8_t *)g_malloc(half);
    c->tmp = (uint8_t *)g_malloc(half);
    c->labels = (uint16_t *)g_malloc(half * sizeof(uint16_t));
    c->probs = (float *)g_malloc(sizeof(float) * LPR_MAX_CHARS * lpr_class_count);
    c->seq_probs = (float *)g_malloc(sizeof(float) * LPR_SEQ_MAX_T * (lpr_class_count + 1));
    if (!c->gray || !c->small || !c->edge || !c->bin || !c->tmp || !c->labels || !c->probs || !c->seq_probs) {
        lpr_destroy(c);
        return NULL;
    }
    return c;
}

void lpr_destroy(lpr_ctx *c)
{
    if (!c) return;
    g_free(c->gray);
    g_free(c->small);
    g_free(c->edge);
    g_free(c->bin);
    g_free(c->tmp);
    g_free(c->labels);
    g_free(c->probs);
    g_free(c->seq_probs);
    g_free(c);
}

int lpr_last_plate(lpr_ctx *c, const uint8_t **plate)
{
    if (!c || !c->has_best_seq) return 0;
    if (plate) *plate = c->best_seq_img;
    return 1;
}

int lpr_last_chars(lpr_ctx *c, const uint8_t **chars)
{
    if (!c) return 0;
    if (chars) *chars = c->best_chars;
    return c->best_nchars;
}

/* ---- 1. 전처리 ------------------------------------------------------- */

static void to_gray(const lpr_image *img, uint8_t *dst)
{
    int x, y, w = img->width, h = img->height;
    int stride = img->stride;
    if (stride <= 0) {
        stride = img->format == LPR_FMT_GRAY8 ? w : (img->format == LPR_FMT_RGB565 ? w * 2 : w * 3);
    }
    for (y = 0; y < h; y++) {
        const uint8_t *s = img->data + (size_t)y * stride;
        uint8_t *d = dst + (size_t)y * w;
        switch (img->format) {
        case LPR_FMT_GRAY8:
            memcpy(d, s, (size_t)w);
            break;
        case LPR_FMT_BGR24:
            for (x = 0; x < w; x++, s += 3) d[x] = (uint8_t)((29 * s[0] + 150 * s[1] + 77 * s[2]) >> 8);
            break;
        case LPR_FMT_RGB24:
            for (x = 0; x < w; x++, s += 3) d[x] = (uint8_t)((77 * s[0] + 150 * s[1] + 29 * s[2]) >> 8);
            break;
        case LPR_FMT_RGB565:
            for (x = 0; x < w; x++, s += 2) {
                uint16_t p = (uint16_t)(s[0] | (s[1] << 8));
                int r = ((p >> 11) & 0x1f) << 3, g = ((p >> 5) & 0x3f) << 2, b = (p & 0x1f) << 3;
                d[x] = (uint8_t)((77 * r + 150 * g + 29 * b) >> 8);
            }
            break;
        }
    }
}

/* 원본 이미지에서 RGB 한 점 읽기 (전기차 색 판별용) */
static void read_rgb(const lpr_image *img, int x, int y, int *r, int *g, int *b)
{
    int stride = img->stride;
    const uint8_t *s;
    if (stride <= 0) {
        stride = img->format == LPR_FMT_GRAY8 ? img->width : (img->format == LPR_FMT_RGB565 ? img->width * 2 : img->width * 3);
    }
    s = img->data + (size_t)y * stride;
    switch (img->format) {
    case LPR_FMT_BGR24: s += x * 3; *b = s[0]; *g = s[1]; *r = s[2]; break;
    case LPR_FMT_RGB24: s += x * 3; *r = s[0]; *g = s[1]; *b = s[2]; break;
    case LPR_FMT_RGB565: {
        uint16_t p;
        s += x * 2;
        p = (uint16_t)(s[0] | (s[1] << 8));
        *r = ((p >> 11) & 0x1f) << 3; *g = ((p >> 5) & 0x3f) << 2; *b = (p & 0x1f) << 3;
        break;
    }
    default: *r = *g = *b = s[x]; break;
    }
}

static void downscale2(const uint8_t *src, int w, int h, uint8_t *dst)
{
    int x, y, sw = w / 2, sh = h / 2;
    for (y = 0; y < sh; y++) {
        const uint8_t *a = src + (size_t)(2 * y) * w, *b = a + w;
        uint8_t *d = dst + (size_t)y * sw;
        for (x = 0; x < sw; x++) d[x] = (uint8_t)((a[2 * x] + a[2 * x + 1] + b[2 * x] + b[2 * x + 1] + 2) >> 2);
    }
}

/* ---- 2. 번호판 후보 검출 -------------------------------------------- */

static int otsu(const uint8_t *p, int n, int stride_rows, int w, int h)
{
    int hist[256] = {0}, i, x, y, total = 0, best_t = 128;
    double sum = 0, sum_b = 0, w_b = 0, best = -1;
    (void)n;
    for (y = 0; y < h; y++)
        for (x = 0; x < w; x++) hist[p[(size_t)y * stride_rows + x]]++;
    for (i = 0; i < 256; i++) { sum += (double)i * hist[i]; total += hist[i]; }
    for (i = 0; i < 256; i++) {
        double w_f, m_b, m_f, between;
        w_b += hist[i];
        if (w_b == 0) continue;
        w_f = total - w_b;
        if (w_f == 0) break;
        sum_b += (double)i * hist[i];
        m_b = sum_b / w_b;
        m_f = (sum - sum_b) / w_f;
        between = w_b * w_f * (m_b - m_f) * (m_b - m_f);
        if (between > best) { best = between; best_t = i; }
    }
    return best_t;
}

/* 세로 에지(수평 방향 밝기 변화): 번호판 글자 영역에 밀집 */
static void sobel_x(const uint8_t *s, int w, int h, uint8_t *d)
{
    int x, y;
    memset(d, 0, (size_t)w * h);
    for (y = 1; y < h - 1; y++) {
        const uint8_t *a = s + (size_t)(y - 1) * w, *b = a + w, *c = b + w;
        uint8_t *o = d + (size_t)y * w;
        for (x = 1; x < w - 1; x++) {
            int gx = (a[x + 1] - a[x - 1]) + 2 * (b[x + 1] - b[x - 1]) + (c[x + 1] - c[x - 1]);
            gx = gx < 0 ? -gx : gx;
            gx >>= 2;
            o[x] = (uint8_t)(gx > 255 ? 255 : gx);
        }
    }
}

/* 사각형 커널 팽창/침식 (분리형) */
static void morph(uint8_t *img, uint8_t *tmp, int w, int h, int kx, int ky, int dilate)
{
    int x, y, i, rx = kx / 2, ry = ky / 2;
    for (y = 0; y < h; y++) {
        const uint8_t *s = img + (size_t)y * w;
        uint8_t *d = tmp + (size_t)y * w;
        for (x = 0; x < w; x++) {
            int v = dilate ? 0 : 255;
            int lo = x - rx < 0 ? 0 : x - rx, hi = x + rx >= w ? w - 1 : x + rx;
            for (i = lo; i <= hi; i++) {
                if (dilate) { if (s[i] > v) v = s[i]; }
                else if (s[i] < v) v = s[i];
            }
            d[x] = (uint8_t)v;
        }
    }
    for (y = 0; y < h; y++) {
        int lo = y - ry < 0 ? 0 : y - ry, hi = y + ry >= h ? h - 1 : y + ry;
        uint8_t *d = img + (size_t)y * w;
        for (x = 0; x < w; x++) {
            int v = dilate ? 0 : 255;
            for (i = lo; i <= hi; i++) {
                uint8_t t = tmp[(size_t)i * w + x];
                if (dilate) { if (t > v) v = t; }
                else if (t < v) v = t;
            }
            d[x] = (uint8_t)v;
        }
    }
}

static uint16_t uf_find(uint16_t *p, uint16_t a)
{
    while (p[a] != a) { p[a] = p[p[a]]; a = p[a]; }
    return a;
}

/* 2-pass 연결요소 라벨링. 반환: 박스 개수 */
static int connected_boxes(lpr_ctx *c, const uint8_t *bin, int w, int h, comp_box *boxes, int max_boxes)
{
    uint16_t *lab = c->labels, *par = c->parent;
    int x, y, next = 1, i, nb = 0;
    uint16_t *remap = c->remap;
    for (y = 0; y < h; y++) {
        for (x = 0; x < w; x++) {
            size_t k = (size_t)y * w + x;
            uint16_t l = 0, u = 0;
            if (!bin[k]) { lab[k] = 0; continue; }
            if (x > 0) l = lab[k - 1];
            if (y > 0) u = lab[k - w];
            if (!l && !u) {
                if (next < MAX_LABELS) { par[next] = (uint16_t)next; lab[k] = (uint16_t)next++; }
                else lab[k] = (uint16_t)(MAX_LABELS - 1);
            } else if (l && u) {
                uint16_t a = uf_find(par, l), b = uf_find(par, u);
                if (a != b) { if (a < b) par[b] = a; else par[a] = b; }
                lab[k] = a < b ? a : b;
            } else {
                lab[k] = l ? l : u;
            }
        }
    }
    for (i = 0; i < MAX_LABELS; i++) remap[i] = 0xffff;
    for (y = 0; y < h; y++) {
        for (x = 0; x < w; x++) {
            size_t k = (size_t)y * w + x;
            uint16_t r;
            comp_box *b;
            if (!lab[k]) continue;
            r = uf_find(par, lab[k]);
            if (remap[r] == 0xffff) {
                if (nb >= max_boxes) continue;
                remap[r] = (uint16_t)nb;
                b = &boxes[nb++];
                b->x0 = b->x1 = x; b->y0 = b->y1 = y; b->count = 0;
            }
            b = &boxes[remap[r]];
            if (x < b->x0) b->x0 = x;
            if (x > b->x1) b->x1 = x;
            if (y < b->y0) b->y0 = y;
            if (y > b->y1) b->y1 = y;
            b->count++;
        }
    }
    return nb;
}

static int detect_candidates(lpr_ctx *c, int w, int h, candidate *cands, int max_c, int kx, int nc)
{
    int sw = w / 2, sh = h / 2, i, j, n, t;
    size_t k, npx = (size_t)sw * sh;
    long esum = 0;

    sobel_x(c->small, sw, sh, c->edge);
    t = otsu(c->edge, 0, sw, sw, sh);
    for (k = 0; k < npx; k++) esum += c->edge[k];
    if (t < 24) t = 24;
    if (t < (int)(2 * esum / (long)npx)) t = (int)(2 * esum / (long)npx);
    for (k = 0; k < npx; k++) c->bin[k] = c->edge[k] > t ? 255 : 0;

    /* 글자 사이를 메워 번호판을 하나의 덩어리로 */
    morph(c->bin, c->tmp, sw, sh, kx, 3, 1);
    morph(c->bin, c->tmp, sw, sh, kx, 3, 0);
    /* 작은 잡음 제거 */
    morph(c->bin, c->tmp, sw, sh, 3, 5, 0);
    morph(c->bin, c->tmp, sw, sh, 3, 5, 1);

    n = connected_boxes(c, c->bin, sw, sh, c->boxes, MAX_LABELS);
    for (i = 0; i < n; i++) {
        comp_box *b = &c->boxes[i];
        int bw = b->x1 - b->x0 + 1, bh = b->y1 - b->y0 + 1;
        float aspect = (float)bw / bh, fill = (float)b->count / (bw * bh), score;
        DBG("blob %d,%d %dx%d fill=%.2f\n", b->x0*2, b->y0*2, bw*2, bh*2, fill);
        if (bw < 24 || bh < 7 || bw > sw - 2 || bh > sh * 9 / 10) continue;
        if (aspect < 1.6f || aspect > 8.0f || fill < 0.35f) continue;
        /* 1줄 번호판 비율(약 4.7)에 가까울수록, 채움률이 높을수록 좋음 */
        score = fill * (1.0f - fabsf(aspect - 4.7f) / 8.0f) * sqrtf((float)bw * bh);
        {
            /* 이미 있는 후보와 크게 겹치면 생략 */
            int dup = 0;
            for (j = 0; j < nc && !dup; j++) {
                lpr_rect *q = &cands[j].r;
                int ix0 = b->x0 * 2 > q->x ? b->x0 * 2 : q->x, iy0 = b->y0 * 2 > q->y ? b->y0 * 2 : q->y;
                int ix1 = (b->x1 + 1) * 2 < q->x + q->w ? (b->x1 + 1) * 2 : q->x + q->w;
                int iy1 = (b->y1 + 1) * 2 < q->y + q->h ? (b->y1 + 1) * 2 : q->y + q->h;
                if (ix1 > ix0 && iy1 > iy0) {
                    int inter = (ix1 - ix0) * (iy1 - iy0), uni = bw * bh * 4 + q->w * q->h - inter;
                    if (inter * 10 > uni * 6) dup = 1;
                }
            }
            if (dup) continue;
        }
        if (nc < max_c) {
            cands[nc].score = score;
            cands[nc].r.x = b->x0 * 2; cands[nc].r.y = b->y0 * 2;
            cands[nc].r.w = bw * 2; cands[nc].r.h = bh * 2;
            nc++;
        } else {
            int worst = 0;
            for (j = 1; j < nc; j++) if (cands[j].score < cands[worst].score) worst = j;
            if (score > cands[worst].score) {
                cands[worst].score = score;
                cands[worst].r.x = b->x0 * 2; cands[worst].r.y = b->y0 * 2;
                cands[worst].r.w = bw * 2; cands[worst].r.h = bh * 2;
            }
        }
    }
    /* 점수 내림차순 정렬 */
    for (i = 1; i < nc; i++) {
        candidate v = cands[i];
        for (j = i - 1; j >= 0 && cands[j].score < v.score; j--) cands[j + 1] = cands[j];
        cands[j + 1] = v;
    }
    return nc;
}

/* ---- 3. 번호판 정규화 (기울기 보정 포함) ---------------------------- */

static uint8_t sample_bilinear(const uint8_t *g, int w, int h, float fx, float fy)
{
    int x0, y0;
    float ax, ay, v;
    const uint8_t *p;
    if (fx < 0) fx = 0;
    if (fy < 0) fy = 0;
    if (fx > w - 1.001f) fx = w - 1.001f;
    if (fy > h - 1.001f) fy = h - 1.001f;
    x0 = (int)fx; y0 = (int)fy; ax = fx - x0; ay = fy - y0;
    p = g + (size_t)y0 * w + x0;
    v = (p[0] * (1 - ax) + p[1] * ax) * (1 - ay) + (p[w] * (1 - ax) + p[w + 1] * ax) * ay;
    return (uint8_t)(v + 0.5f);
}

/* 기울기(전단) 추정: 에지 점의 행 투영이 가장 날카로운 각도 */
static float estimate_skew(lpr_ctx *c, int w, int h, lpr_rect r)
{
    int *hist = c->skew_hist;
    const uint8_t *g = c->gray;
    (void)h;
    float best_t = 0, best_s = -1;
    int a, x, y;
    for (a = -12; a <= 12; a += 1) {
        float t = tanf((float)a * 3.14159265f / 180.0f), s = 0;
        int hn = r.h + 2 * (int)(r.w * 0.22f) + 2, off = hn / 2 - r.h / 2, i;
        if (hn > 512) hn = 512;
        memset(hist, 0, sizeof(int) * hn);
        for (y = r.y + 1; y < r.y + r.h - 1; y += 1) {
            const uint8_t *p = g + (size_t)y * w;
            for (x = r.x + 1; x < r.x + r.w - 1; x += 2) {
                int d = p[x + 1] - p[x - 1];
                if (d > 40 || d < -40) {
                    int row = (int)((y - r.y) - (x - r.x - r.w / 2) * t) + off;
                    if (row >= 0 && row < hn) hist[row]++;
                }
            }
        }
        for (i = 0; i < hn; i++) s += (float)hist[i] * hist[i];
        if (s > best_s * 1.02f) { best_s = s; best_t = t; }
    }
    return best_t;
}

/* r 영역을 기울기 보정해 높이 PLATE_H로 정규화 */
static void normalize_plate(lpr_ctx *c, int w, int h, lpr_rect r, float skew)
{
    int x, y, pw = (int)((float)r.w * PLATE_H / r.h + 0.5f);
    float sx, sy;
    if (pw > PLATE_MAX_W) pw = PLATE_MAX_W;
    if (pw < 16) pw = 16;
    c->plate_w = pw;
    sx = (float)r.w / pw;
    sy = (float)r.h / PLATE_H;
    for (y = 0; y < PLATE_H; y++) {
        for (x = 0; x < pw; x++) {
            float fx = r.x + (x + 0.5f) * sx - 0.5f;
            float fy = r.y + (y + 0.5f) * sy - 0.5f + (fx - (r.x + r.w / 2.0f)) * skew;
            c->plate[y * PLATE_MAX_W + x] = sample_bilinear(c->gray, w, h, fx, fy);
        }
    }
}

/* ---- 4. 글자 분할 ---------------------------------------------------- */

/* 이진화(글자=1): 극성은 가운데 영역 Otsu로 정하고, 임계값은 지역 평균(조명·배경 변화에 강함) */
static int binarize_plate(lpr_ctx *c)
{
    int pw = c->plate_w, x, y, t, dark = 0, n = 0, rad = PLATE_H / 3, W1 = pw + 1;
    int32_t *I = c->integ;
    int cx0 = pw / 6, cx1 = pw - pw / 6;
    t = otsu(c->plate + (PLATE_H / 4) * PLATE_MAX_W + cx0, 0, PLATE_MAX_W, cx1 - cx0, PLATE_H / 2);
    /* 가운데 띠에서 소수 쪽을 글자로 본다 */
    for (y = PLATE_H / 4; y < PLATE_H * 3 / 4; y++)
        for (x = cx0; x < cx1; x++, n++)
            if (c->plate[y * PLATE_MAX_W + x] <= t) dark++;
    dark = dark * 2 < n;
    for (x = 0; x <= pw; x++) I[x] = 0;
    for (y = 1; y <= PLATE_H; y++) {
        int32_t rs = 0;
        I[y * W1] = 0;
        for (x = 1; x <= pw; x++) {
            rs += c->plate[(y - 1) * PLATE_MAX_W + x - 1];
            I[y * W1 + x] = I[(y - 1) * W1 + x] + rs;
        }
    }
    for (y = 0; y < PLATE_H; y++) {
        int ya = y - rad < 0 ? 0 : y - rad, yb = y + rad + 1 > PLATE_H ? PLATE_H : y + rad + 1;
        for (x = 0; x < pw; x++) {
            int xa = x - rad < 0 ? 0 : x - rad, xb = x + rad + 1 > pw ? pw : x + rad + 1;
            int32_t sum = I[yb * W1 + xb] - I[ya * W1 + xb] - I[yb * W1 + xa] + I[ya * W1 + xa];
            int mean = sum / ((yb - ya) * (xb - xa));
            int v = c->plate[y * PLATE_MAX_W + x];
            c->plate_bin[y * PLATE_MAX_W + x] = (uint8_t)(dark ? v < mean - 12 : v > mean + 12);
        }
    }
    return dark;
}

/* 행마다 0/1 변화 횟수로 글자 띠(위/아래) 찾기 */
static int find_text_band(lpr_ctx *c, int *y0, int *y1)
{
    int pw = c->plate_w, x, y, tr[PLATE_H], best_len = 0, cur = 0, start = 0, thr = 8;
    for (y = 0; y < PLATE_H; y++) {
        const uint8_t *p = c->plate_bin + y * PLATE_MAX_W;
        tr[y] = 0;
        for (x = 1; x < pw; x++) tr[y] += p[x] != p[x - 1];
    }
    *y0 = 0; *y1 = PLATE_H - 1;
    for (y = 0; y <= PLATE_H; y++) {
        if (y < PLATE_H && tr[y] >= thr) {
            if (!cur) start = y;
            cur++;
        } else {
            if (cur > best_len) { best_len = cur; *y0 = start; *y1 = y - 1; }
            cur = 0;
        }
    }
    return best_len >= PLATE_H / 4;
}

static int segment_chars(lpr_ctx *c, int by0, int by1, seg *segs, int max_segs, int *med_out)
{
    int pw = c->plate_w, bh = by1 - by0 + 1, x, y, n = 0, i, j;
    int col[PLATE_MAX_W];
    int widths[MAX_SEGS], med;
    seg raw[MAX_SEGS];
    int nraw = 0, in = 0, start = 0, min_col = bh / 12 > 1 ? bh / 12 : 1;

    for (x = 0; x < pw; x++) {
        col[x] = 0;
        for (y = by0; y <= by1; y++) col[x] += c->plate_bin[y * PLATE_MAX_W + x];
    }
    for (x = 0; x <= pw; x++) {
        int on = x < pw && col[x] >= min_col;
        if (on && !in) { start = x; in = 1; }
        else if (!on && in) {
            in = 0;
            if (nraw < MAX_SEGS) { raw[nraw].x0 = start; raw[nraw].x1 = x - 1; nraw++; }
        }
    }
    /* 세로 범위 계산, 테두리/잡음 제거 */
    for (i = 0; i < nraw; i++) {
        int cnt = 0, area, sw2 = raw[i].x1 - raw[i].x0 + 1;
        raw[i].y0 = by1; raw[i].y1 = by0;
        for (y = by0; y <= by1; y++)
            for (x = raw[i].x0; x <= raw[i].x1; x++)
                if (c->plate_bin[y * PLATE_MAX_W + x]) {
                    if (y < raw[i].y0) raw[i].y0 = y;
                    if (y > raw[i].y1) raw[i].y1 = y;
                    cnt++;
                }
        area = sw2 * (raw[i].y1 - raw[i].y0 + 1);
        if (raw[i].y1 < raw[i].y0 || (area > 0 && cnt > area * 9 / 10 && sw2 < bh / 3) ||
            sw2 > bh * 2 || raw[i].x0 == 0 || raw[i].x1 == pw - 1 ||
            (area > 0 && cnt > area * 8 / 10 && sw2 >= bh / 4)) {
            raw[i].x1 = -1; /* 제거 표시 (테두리 막대, 덩어리) */
        }
    }
    for (i = 0, j = 0; i < nraw; i++) if (raw[i].x1 >= 0) raw[j++] = raw[i];
    nraw = j;
    if (nraw == 0) return 0;

    /* 기준 글자 폭: 키가 큰 조각들의 중앙값 */
    for (i = 0, n = 0; i < nraw; i++)
        if (raw[i].y1 - raw[i].y0 + 1 >= bh * 6 / 10) widths[n++] = raw[i].x1 - raw[i].x0 + 1;
    if (n == 0) return 0;
    for (i = 1; i < n; i++) { int v = widths[i]; for (j = i - 1; j >= 0 && widths[j] > v; j--) widths[j + 1] = widths[j]; widths[j + 1] = v; }
    med = widths[n / 2];
    *med_out = med;

    /* 한글 자모(예: ㄱ + ㅏ)처럼 쪼개진 조각 병합 */
    n = 0;
    for (i = 0; i < nraw; i++) {
        seg s = raw[i];
        while (i + 1 < nraw) {
            int span = raw[i + 1].x1 - s.x0 + 1;
            int w0 = s.x1 - s.x0 + 1, w1 = raw[i + 1].x1 - raw[i + 1].x0 + 1;
            if ((w0 < med * 3 / 4 || w1 < med * 3 / 4) && span <= med * 13 / 10 &&
                !(w0 < med / 3 && s.y1 - s.y0 + 1 >= bh * 7 / 10) /* 숫자 1은 단독 */) {
                i++;
                s.x1 = raw[i].x1;
                if (raw[i].y0 < s.y0) s.y0 = raw[i].y0;
                if (raw[i].y1 > s.y1) s.y1 = raw[i].y1;
            } else break;
        }
        if (s.y1 - s.y0 + 1 < bh * 45 / 100) continue; /* 너무 작은 조각 */
        if (n < max_segs) segs[n++] = s;
    }
    /* 글자가 너무 많으면 높이가 작은 바깥쪽 조각부터 제거 */
    while (n > 9) {
        int hl = segs[0].y1 - segs[0].y0, hr = segs[n - 1].y1 - segs[n - 1].y0;
        if (hl < hr) { for (i = 1; i < n; i++) segs[i - 1] = segs[i]; }
        n--;
    }
    return n;
}

/* 글자 하나를 32x32로 (글자=흰색) */
static void extract_char(lpr_ctx *c, const seg *s, uint8_t *out)
{
    int cw = s->x1 - s->x0 + 1, ch = s->y1 - s->y0 + 1, x, y;
    int inner = LPR_CHAR_SIZE - 4, dw, dh, ox, oy;
    float scale;
    memset(out, 0, LPR_CHAR_SIZE * LPR_CHAR_SIZE);
    scale = (float)inner / (cw > ch ? cw : ch);
    dw = (int)(cw * scale + 0.5f); dh = (int)(ch * scale + 0.5f);
    if (dw < 1) dw = 1;
    if (dh < 1) dh = 1;
    ox = (LPR_CHAR_SIZE - dw) / 2; oy = (LPR_CHAR_SIZE - dh) / 2;
    for (y = 0; y < dh; y++) {
        for (x = 0; x < dw; x++) {
            /* 박스 평균(영역 샘플링) */
            float fx0 = s->x0 + x / scale, fy0 = s->y0 + y / scale;
            float fx1 = s->x0 + (x + 1) / scale, fy1 = s->y0 + (y + 1) / scale;
            int ix, iy, sum = 0, cnt = 0;
            for (iy = (int)fy0; iy < (int)ceilf(fy1) && iy <= s->y1; iy++)
                for (ix = (int)fx0; ix < (int)ceilf(fx1) && ix <= s->x1; ix++) {
                    sum += c->plate_bin[iy * PLATE_MAX_W + ix];
                    cnt++;
                }
            out[(oy + y) * LPR_CHAR_SIZE + ox + x] = (uint8_t)(cnt ? (sum * 255 + cnt / 2) / cnt : 0);
        }
    }
}

/* ---- 5. 형식에 맞춰 해석 -------------------------------------------- */

static float decode_plate(lpr_ctx *c, int n, char *text, size_t text_size)
{
    int nc = lpr_class_count, i, k, hpos;
    float conf = 0, minp = 1;
    size_t len = 0;
    if (n == 7) hpos = 2;
    else if (n == 8) hpos = 3;
    else return 0;
    text[0] = 0;
    for (i = 0; i < n; i++) {
        const float *p = c->probs + (size_t)i * nc;
        int lo = i == hpos ? NUM_DIGITS : 0, hi = i == hpos ? nc : NUM_DIGITS, best = lo;
        const char *lab;
        size_t l;
        for (k = lo + 1; k < hi; k++) if (p[k] > p[best]) best = k;
        conf += p[best];
        if (p[best] < minp) minp = p[best];
        lab = lpr_class_labels[best];
        l = strlen(lab);
        if (len + l + 1 >= text_size) break;
        memcpy(text + len, lab, l + 1);
        len += l;
    }
    conf /= n;
    /* 매우 불확실한 글자가 있으면 감점 */
    return minp < 0.1f ? conf * 0.5f : conf;
}

/* ---- 방식 B: 시퀀스 인식 ------------------------------------------- */

/* 정규화 번호판에서 글자 영역(+여백)을 잘라 LPR_SEQ_W x LPR_SEQ_H, 글자=어두움으로 */
static void build_seq_image(lpr_ctx *c, int dark, int have_band, int by0, int by1)
{
    int pw = c->plate_w, x, y, x0 = 0, x1 = pw - 1, y0 = 0, y1 = PLATE_H - 1, bh, mn = 255, mx = 0;
    float sx, sy;
    if (have_band) {
        int col_min = 2;
        bh = by1 - by0 + 1;
        /* 글자가 있는 가로 범위 */
        for (x0 = 0; x0 < pw; x0++) {
            int cnt = 0;
            for (y = by0; y <= by1; y++) cnt += c->plate_bin[y * PLATE_MAX_W + x0];
            if (cnt >= col_min && x0 > 0) break;
        }
        for (x1 = pw - 1; x1 > x0; x1--) {
            int cnt = 0;
            for (y = by0; y <= by1; y++) cnt += c->plate_bin[y * PLATE_MAX_W + x1];
            if (cnt >= col_min && x1 < pw - 1) break;
        }
        y0 = clampi(by0 - bh / 6, 0, PLATE_H - 1);
        y1 = clampi(by1 + bh / 6, y0 + 1, PLATE_H - 1);
        x0 = clampi(x0 - bh / 5, 0, pw - 2);
        x1 = clampi(x1 + bh / 5, x0 + 1, pw - 1);
    }
    sx = (float)(x1 - x0 + 1) / LPR_SEQ_W;
    sy = (float)(y1 - y0 + 1) / LPR_SEQ_H;
    for (y = 0; y < LPR_SEQ_H; y++)
        for (x = 0; x < LPR_SEQ_W; x++) {
            float fx = x0 + (x + 0.5f) * sx - 0.5f, fy = y0 + (y + 0.5f) * sy - 0.5f;
            int ix = clampi((int)fx, 0, pw - 2), iy = clampi((int)fy, 0, PLATE_H - 2);
            float ax = fx - ix, ay = fy - iy;
            const uint8_t *p = c->plate + iy * PLATE_MAX_W + ix;
            int v;
            if (ax < 0) ax = 0;
            if (ay < 0) ay = 0;
            v = (int)((p[0] * (1 - ax) + p[1] * ax) * (1 - ay) + (p[PLATE_MAX_W] * (1 - ax) + p[PLATE_MAX_W + 1] * ax) * ay + 0.5f);
            if (!dark) v = 255 - v;
            c->seq_img[y * LPR_SEQ_W + x] = (uint8_t)v;
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
    /* 명암 늘이기 */
    if (mx - mn > 8)
        for (x = 0; x < LPR_SEQ_W * LPR_SEQ_H; x++)
            c->seq_img[x] = (uint8_t)((c->seq_img[x] - mn) * 255 / (mx - mn));
}

/* CTC 탐욕 디코딩 + 형식 검사. 반환: 신뢰도(형식이 틀리면 크게 감점) */
static float decode_ctc(lpr_ctx *c, int T, char *text, size_t text_size, int *nchars)
{
    int nc = lpr_class_count, C = nc + 1, t, k, prev = -1, n = 0, hpos = -1, ok;
    int idx[LPR_MAX_CHARS * 2];
    float conf = 0, minp = 1;
    size_t len = 0;
    text[0] = 0;
    for (t = 0; t < T; t++) {
        const float *p = c->seq_probs + (size_t)t * C;
        int best = 0;
        for (k = 1; k < C; k++) if (p[k] > p[best]) best = k;
        if (best != nc && best != prev) {
            if (n < LPR_MAX_CHARS * 2) {
                idx[n++] = best;
                conf += p[best];
                if (p[best] < minp) minp = p[best];
            }
        }
        prev = best;
    }
    *nchars = n;
    if (n == 0) return 0;
    conf /= n;
    for (k = 0; k < n; k++) {
        const char *lab = lpr_class_labels[idx[k]];
        size_t l = strlen(lab);
        if (len + l + 1 >= text_size) break;
        memcpy(text + len, lab, l + 1);
        len += l;
    }
    /* 형식: 숫자 2~3 + 한글 1 + 숫자 4 */
    if (n == 7) hpos = 2;
    else if (n == 8) hpos = 3;
    ok = hpos >= 0;
    for (k = 0; ok && k < n; k++) ok = (k == hpos) ? !lpr_class_is_digit(idx[k]) : lpr_class_is_digit(idx[k]);
    if (!ok) return conf * 0.3f;
    return minp < 0.1f ? conf * 0.5f : conf;
}

static int detect_ev(const lpr_image *img, lpr_rect r)
{
    /* 번호판 안쪽 밝은 픽셀(바탕)의 평균 색 */
    long sr = 0, sg = 0, sb = 0, n = 0;
    int x, y, step = r.w / 40 > 1 ? r.w / 40 : 1;
    for (y = r.y + r.h / 6; y < r.y + r.h * 5 / 6; y += step)
        for (x = r.x + r.w / 10; x < r.x + r.w * 9 / 10; x += step) {
            int cr, cg, cb;
            read_rgb(img, x, y, &cr, &cg, &cb);
            if (cr + cg + cb > 240) { sr += cr; sg += cg; sb += cb; n++; }
        }
    if (n < 10) return 0;
    sr /= n; sg /= n; sb /= n;
    return sb > sr + 40 && sb > sg - 10;
}

/* ---- 메인 ------------------------------------------------------------ */

int lpr_recognize(lpr_ctx *c, const lpr_image *img, lpr_result *res)
{
    int w, h, nc, ci, best_n = 0;
    float best_conf = -1;
    candidate cands[MAX_CANDS];
    int64_t t0, t1, t_seg = 0, t_cls = 0;

    if (!c || !img || !img->data || !res) return -1;
    w = img->width; h = img->height;
    if (w > c->max_w || h > c->max_h || w < 32 || h < 32) return -2;
    memset(res, 0, sizeof(*res));
    c->best_nchars = 0;
    c->has_best_seq = 0;

    t0 = now_us(c);
    to_gray(img, c->gray);
    downscale2(c->gray, w, h, c->small);
    t1 = now_us(c);
    res->t_preprocess_us = t1 - t0;

    nc = detect_candidates(c, w, h, cands, c->cfg.max_candidates, 9, 0);
    nc = detect_candidates(c, w, h, cands, c->cfg.max_candidates, 17, nc);
    /* 번호판만 잘린 사진 대비: 이미지 전체도 후보로 (가로세로 비율이 번호판에 가까울 때) */
    if (nc < c->cfg.max_candidates && w >= h * 3 / 2 && w <= h * 7) {
        cands[nc].r.x = 0; cands[nc].r.y = 0; cands[nc].r.w = w; cands[nc].r.h = h;
        cands[nc].score = 0;
        nc++;
    }
    res->num_candidates = nc;
    res->t_detect_us = now_us(c) - t1;

    for (ci = 0; ci < nc; ci++) {
        lpr_rect r = cands[ci].r;
        int padx = r.w / 8, pady = r.h / 5, by0 = 0, by1 = PLATE_H - 1, n, i, hyp, med_w, dark;
        seg segs[MAX_SEGS];
        float skew, conf;
        char text[LPR_MAX_TEXT];
        int64_t ts = now_us(c), tc;

        r.x = clampi(r.x - padx, 0, w - 2);
        r.y = clampi(r.y - pady, 0, h - 2);
        r.w = clampi(r.w + 2 * padx, 8, w - r.x);
        r.h = clampi(r.h + 2 * pady, 8, h - r.y);

        skew = estimate_skew(c, w, h, r);
        normalize_plate(c, w, h, r, skew);
        dark = binarize_plate(c);
        DBG("cand %d,%d %dx%d skew=%.3f\n", r.x, r.y, r.w, r.h, skew);
        if (c->cfg.method == LPR_METHOD_SEQUENCE) {
            int have_band = find_text_band(c, &by0, &by1), T, nch;
            /* 번호판 검증: 글자 줄(행 방향 명암 변화가 많은 띠)이 없으면 번호판이 아닌 것으로 본다.
               LPRNet은 번호판만 학습해 번호판이 아닌 영역도 번호처럼 읽는 경우가 있다. */
            if (!have_band) { DBG("  seq: no band\n"); t_seg += now_us(c) - ts; continue; }
            build_seq_image(c, dark, have_band, by0, by1);
            tc = now_us(c);
            t_seg += tc - ts;
            T = c->cfg.seq(c->cfg.seq_user, c->seq_img, c->seq_probs, LPR_SEQ_MAX_T, lpr_class_count + 1);
            if (T <= 0 || T > LPR_SEQ_MAX_T) { t_cls += now_us(c) - tc; continue; }
            conf = decode_ctc(c, T, text, sizeof(text), &nch);
            t_cls += now_us(c) - tc;
            DBG("  seq %s conf=%.3f\n", text, conf);
            if (conf > best_conf) {
                best_conf = conf;
                best_n = nch > 0 ? nch : 1;
                memcpy(res->text, text, sizeof(text));
                res->plate = r;
                res->num_chars = 0;
                memcpy(c->best_seq_img, c->seq_img, sizeof(c->seq_img));
                c->has_best_seq = 1;
            }
            if (best_conf > 0.9f) break;
            continue;
        }
        if (!find_text_band(c, &by0, &by1)) { DBG("  no band\n"); DUMP(c->plate, c->plate_w, PLATE_H, PLATE_MAX_W, 1, "/tmp/nb_plate.pgm"); DUMP(c->plate_bin, c->plate_w, PLATE_H, PLATE_MAX_W, 255, "/tmp/nb_bin.pgm"); t_seg += now_us(c) - ts; continue; }
        n = segment_chars(c, by0, by1, segs, MAX_SEGS, &med_w);
        DBG("  band %d-%d segs=%d\n", by0, by1, n); DUMP(c->plate_bin, c->plate_w, PLATE_H, PLATE_MAX_W, 255, "/tmp/sg_bin.pgm"); for (i = 0; i < n; i++) DBG("   seg %d-%d %d-%d\n", segs[i].x0, segs[i].x1, segs[i].y0, segs[i].y1);
        if (n < 7 || n > 9) { t_seg += now_us(c) - ts; continue; }
        t_seg += now_us(c) - ts;

        /* 분할 가설: 그대로 + 한글 자리 근처에서 이웃 두 조각을 합친 경우.
           분류기 신뢰도가 가장 높은 가설을 고른다. */
        for (hyp = -1; hyp <= 3 * 6 - 2; hyp++) {
            /* hyp = drop * 6 + (merge + 1), drop: 0=없음 1=맨앞 제거 2=맨뒤 제거 */
            seg hs[MAX_SEGS];
            int hn = 0, drop = (hyp + 1) / 6, merge = (hyp + 1) % 6 - 1;
            int lo = drop == 1 ? 1 : 0, hi = drop == 2 ? n - 1 : n;
            if (drop > 0 && n < 8) break;
            if (merge >= 0) {
                if (lo + merge + 1 >= hi) continue;
                if (segs[lo + merge + 1].x1 - segs[lo + merge].x0 + 1 > med_w * 17 / 10) continue;
            }
            for (i = lo; i < hi; i++) {
                hs[hn] = segs[i];
                if (merge >= 0 && i == lo + merge) {
                    hs[hn].x1 = segs[i + 1].x1;
                    if (segs[i + 1].y0 < hs[hn].y0) hs[hn].y0 = segs[i + 1].y0;
                    if (segs[i + 1].y1 > hs[hn].y1) hs[hn].y1 = segs[i + 1].y1;
                    i++;
                }
                hn++;
            }
            if (hn < 7 || hn > 8) continue;
            ts = now_us(c);
            for (i = 0; i < hn; i++) extract_char(c, &hs[i], c->chars + i * LPR_CHAR_SIZE * LPR_CHAR_SIZE);
            tc = now_us(c);
            t_seg += tc - ts;
            if (c->cfg.classify(c->cfg.classify_user, c->chars, hn, c->probs, lpr_class_count) != 0) {
                t_cls += now_us(c) - tc;
                continue;
            }
            conf = decode_plate(c, hn, text, sizeof(text));
            /* 조각을 버리거나 합친 가설은 약간 불리하게 (그대로인 분할을 우선) */
            if (drop) conf -= 0.05f;
            if (merge >= 0) conf -= 0.02f;
            t_cls += now_us(c) - tc;
            DBG("  hyp %d n=%d conf=%.3f %s\n", hyp, hn, conf, text);

            if (conf > best_conf) {
                float scale = (float)r.w / c->plate_w;
                best_conf = conf;
                best_n = hn;
                memcpy(res->text, text, sizeof(text));
                res->plate = r;
                res->num_chars = hn;
                for (i = 0; i < hn; i++) {
                    res->chars[i].x = (int)(hs[i].x0 * scale);
                    res->chars[i].y = (int)(hs[i].y0 * (float)r.h / PLATE_H);
                    res->chars[i].w = (int)((hs[i].x1 - hs[i].x0 + 1) * scale);
                    res->chars[i].h = (int)((hs[i].y1 - hs[i].y0 + 1) * (float)r.h / PLATE_H);
                }
                memcpy(c->best_chars, c->chars, (size_t)hn * LPR_CHAR_SIZE * LPR_CHAR_SIZE);
                c->best_nchars = hn;
            }
        }
        if (best_conf > 0.9f) break; /* 충분히 확실하면 나머지 후보 생략 */
    }

    res->t_segment_us = t_seg;
    res->t_classify_us = t_cls;
    if (best_n > 0) {
        res->confidence = best_conf;
        res->found = best_conf >= c->cfg.min_confidence;
        res->is_ev = detect_ev(img, res->plate);
    }
    res->t_total_us = now_us(c) - t0;
    return 0;
}
