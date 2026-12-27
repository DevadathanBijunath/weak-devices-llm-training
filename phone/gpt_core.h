/*
gpt_core.h: the model part of PhoneGPT's phone_gpt.c (commit f8a084c, MIT, see LICENSE-phonegpt), used by phone_trainer.c.
Changed here: exact GELU instead of the tanh approximation, to match nanoGPT.

Original description. phone_gpt.c: train a small GPT from random initialisation on a phone CPU.
Adapted from Andrej Karpathy's llm.c train_gpt2.c (MIT licence, see LICENSE).
Changes: random init (no checkpoint), character-level data, a pthread pool with dynamic
chunks (big.LITTLE friendly) instead of OpenMP, NEON matmul kernel, O(T^2) attention
backward, AdamW with weight-decay mask and grad clipping (nanoGPT style), cosine LR,
fixed held-out eval batches, thermal pause, checkpoints and samples, optional dropout on
the embedding and the two residual branches (-dropout p; nanoGPT also drops attention weights, this does not).
Build: zig cc -target aarch64-linux-musl -O3 -ffast-math -static -o phone_gpt phone_gpt.c -lpthread -lm
*/
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>
#include <stdatomic.h>
#include <unistd.h>
#ifdef __aarch64__
#include <arm_neon.h>
#endif

static void* xmalloc(size_t n) { void* p = malloc(n); if (!p) { fprintf(stderr, "malloc %zu failed\n", n); exit(1); } return p; }
static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec / 1e9; }

// ----------------------------------------------------------------------------
// thread pool: parallel_for(n, chunk, fn, ctx) runs fn(ctx, s, e) over [0,n) in chunks

typedef void (*range_fn)(void* ctx, int s, int e);
static int g_nthreads = 1;
static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_cv = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_done = PTHREAD_COND_INITIALIZER;
static int g_gen = 0, g_active = 0, g_n = 0, g_chunk = 1;
static range_fn g_fn; static void* g_ctx;
static atomic_int g_next;

static void run_chunks(void) {
    for (;;) {
        int s = atomic_fetch_add(&g_next, g_chunk);
        if (s >= g_n) break;
        int e = s + g_chunk; if (e > g_n) e = g_n;
        g_fn(g_ctx, s, e);
    }
}
static void* worker(void* arg) {
    (void)arg; int my_gen = 0;
    for (;;) {
        pthread_mutex_lock(&g_mu);
        while (g_gen == my_gen) pthread_cond_wait(&g_cv, &g_mu);
        my_gen = g_gen;
        pthread_mutex_unlock(&g_mu);
        run_chunks();
        pthread_mutex_lock(&g_mu);
        if (--g_active == 0) pthread_cond_signal(&g_done);
        pthread_mutex_unlock(&g_mu);
    }
    return NULL;
}
static void pool_init(int n) {
    g_nthreads = n;
    for (int i = 0; i < n - 1; i++) { pthread_t t; pthread_create(&t, NULL, worker, NULL); pthread_detach(t); }
}
static void parallel_for(int n, int chunk, range_fn fn, void* ctx) {
    if (chunk < 1) chunk = 1;
    if (g_nthreads <= 1 || n <= chunk) { fn(ctx, 0, n); return; }
    pthread_mutex_lock(&g_mu);
    g_fn = fn; g_ctx = ctx; g_n = n; g_chunk = chunk; atomic_store(&g_next, 0);
    g_active = g_nthreads - 1; g_gen++;
    pthread_cond_broadcast(&g_cv);
    pthread_mutex_unlock(&g_mu);
    run_chunks();
    pthread_mutex_lock(&g_mu);
    while (g_active > 0) pthread_cond_wait(&g_done, &g_mu);
    pthread_mutex_unlock(&g_mu);
}
static int auto_chunk(int n) { int c = n / (g_nthreads * 8); return c < 1 ? 1 : c; }

// ----------------------------------------------------------------------------
// layers. B = batch, T = time, C = channels, V = vocab (Vp padded to a multiple of 4)

static void encoder_forward(float* out, const int* inp, const float* wte, const float* wpe, int B, int T, int C) {
    for (int b = 0; b < B; b++) for (int t = 0; t < T; t++) {
        float* o = out + (size_t)(b * T + t) * C; const float* we = wte + (size_t)inp[b * T + t] * C; const float* wp = wpe + (size_t)t * C;
        for (int i = 0; i < C; i++) o[i] = we[i] + wp[i];
    }
}
static void encoder_backward(float* dwte, float* dwpe, const float* dout, const int* inp, int B, int T, int C) {
    for (int b = 0; b < B; b++) for (int t = 0; t < T; t++) {
        const float* d = dout + (size_t)(b * T + t) * C; float* dwe = dwte + (size_t)inp[b * T + t] * C; float* dwp = dwpe + (size_t)t * C;
        for (int i = 0; i < C; i++) { dwe[i] += d[i]; dwp[i] += d[i]; }
    }
}

typedef struct { float *out, *mean, *rstd; const float *inp, *w, *bias, *dout; float *dinp, *dw, *db; int C, N; } LNCtx;
static void ln_fwd_range(void* p, int s, int e) {
    LNCtx* c = p; int C = c->C;
    for (int r = s; r < e; r++) {
        const float* x = c->inp + (size_t)r * C;
        float m = 0; for (int i = 0; i < C; i++) m += x[i]; m /= C;
        float v = 0; for (int i = 0; i < C; i++) { float d = x[i] - m; v += d * d; } v /= C;
        float rs = 1.0f / sqrtf(v + 1e-5f);
        float* o = c->out + (size_t)r * C;
        for (int i = 0; i < C; i++) o[i] = (x[i] - m) * rs * c->w[i] + c->bias[i];
        c->mean[r] = m; c->rstd[r] = rs;
    }
}
static void layernorm_forward(float* out, float* mean, float* rstd, const float* inp, const float* w, const float* b, int N, int C) {
    LNCtx c = { .out = out, .mean = mean, .rstd = rstd, .inp = inp, .w = w, .bias = b, .C = C, .N = N };
    parallel_for(N, auto_chunk(N), ln_fwd_range, &c);
}
static void ln_bwd_rows(void* p, int s, int e) {
    LNCtx* c = p; int C = c->C;
    for (int r = s; r < e; r++) {
        const float* d = c->dout + (size_t)r * C; const float* x = c->inp + (size_t)r * C; float* dx = c->dinp + (size_t)r * C;
        float m = c->mean[r], rs = c->rstd[r], dm = 0, dnm = 0;
        for (int i = 0; i < C; i++) { float n = (x[i] - m) * rs; float dn = c->w[i] * d[i]; dm += dn; dnm += dn * n; }
        dm /= C; dnm /= C;
        for (int i = 0; i < C; i++) { float n = (x[i] - m) * rs; float dn = c->w[i] * d[i]; dx[i] += (dn - dm - n * dnm) * rs; }
    }
}
static void ln_bwd_cols(void* p, int s, int e) {
    LNCtx* c = p; int C = c->C;
    for (int i = s; i < e; i++) {
        float gw = 0, gb = 0;
        for (int r = 0; r < c->N; r++) {
            float d = c->dout[(size_t)r * C + i]; float n = (c->inp[(size_t)r * C + i] - c->mean[r]) * c->rstd[r];
            gw += n * d; gb += d;
        }
        c->dw[i] += gw; c->db[i] += gb;
    }
}
static void layernorm_backward(float* dinp, float* dw, float* db, const float* dout, const float* inp, const float* w,
                               const float* mean, const float* rstd, int N, int C) {
    LNCtx c = { .dinp = dinp, .dw = dw, .db = db, .dout = dout, .inp = inp, .w = w, .mean = mean, .rstd = rstd, .C = C, .N = N };
    parallel_for(N, auto_chunk(N), ln_bwd_rows, &c);
    parallel_for(C, auto_chunk(C), ln_bwd_cols, &c);
}

// matmul: out (N,OC) = inp (N,C) @ W(OC,C)^T + bias. N % 4 == 0, C % 4 == 0, OC % 4 == 0.
typedef struct { float* out; const float *inp, *w, *bias, *dout; float *dinp, *dw, *db; int N, C, OC; } MMCtx;
static void mm_fwd_range(void* p, int s, int e) {
    MMCtx* c = p; int C = c->C, OC = c->OC;
    for (int blk = s; blk < e; blk++) {
        int r0 = blk * 4;
        const float* x0 = c->inp + (size_t)(r0 + 0) * C; const float* x1 = x0 + C; const float* x2 = x1 + C; const float* x3 = x2 + C;
        for (int o = 0; o < OC; o += 4) {
            const float* w0 = c->w + (size_t)o * C; const float* w1 = w0 + C; const float* w2 = w1 + C; const float* w3 = w2 + C;
            float res[4][4];
#ifdef __aarch64__
            float32x4_t a00 = vdupq_n_f32(0), a01 = a00, a02 = a00, a03 = a00, a10 = a00, a11 = a00, a12 = a00, a13 = a00,
                        a20 = a00, a21 = a00, a22 = a00, a23 = a00, a30 = a00, a31 = a00, a32 = a00, a33 = a00;
            for (int i = 0; i < C; i += 4) {
                float32x4_t X0 = vld1q_f32(x0 + i), X1 = vld1q_f32(x1 + i), X2 = vld1q_f32(x2 + i), X3 = vld1q_f32(x3 + i);
                float32x4_t W0 = vld1q_f32(w0 + i), W1 = vld1q_f32(w1 + i), W2 = vld1q_f32(w2 + i), W3 = vld1q_f32(w3 + i);
                a00 = vfmaq_f32(a00, X0, W0); a01 = vfmaq_f32(a01, X0, W1); a02 = vfmaq_f32(a02, X0, W2); a03 = vfmaq_f32(a03, X0, W3);
                a10 = vfmaq_f32(a10, X1, W0); a11 = vfmaq_f32(a11, X1, W1); a12 = vfmaq_f32(a12, X1, W2); a13 = vfmaq_f32(a13, X1, W3);
                a20 = vfmaq_f32(a20, X2, W0); a21 = vfmaq_f32(a21, X2, W1); a22 = vfmaq_f32(a22, X2, W2); a23 = vfmaq_f32(a23, X2, W3);
                a30 = vfmaq_f32(a30, X3, W0); a31 = vfmaq_f32(a31, X3, W1); a32 = vfmaq_f32(a32, X3, W2); a33 = vfmaq_f32(a33, X3, W3);
            }
            res[0][0] = vaddvq_f32(a00); res[0][1] = vaddvq_f32(a01); res[0][2] = vaddvq_f32(a02); res[0][3] = vaddvq_f32(a03);
            res[1][0] = vaddvq_f32(a10); res[1][1] = vaddvq_f32(a11); res[1][2] = vaddvq_f32(a12); res[1][3] = vaddvq_f32(a13);
            res[2][0] = vaddvq_f32(a20); res[2][1] = vaddvq_f32(a21); res[2][2] = vaddvq_f32(a22); res[2][3] = vaddvq_f32(a23);
            res[3][0] = vaddvq_f32(a30); res[3][1] = vaddvq_f32(a31); res[3][2] = vaddvq_f32(a32); res[3][3] = vaddvq_f32(a33);
#else
            const float* xs[4] = { x0, x1, x2, x3 }; const float* ws[4] = { w0, w1, w2, w3 };
            for (int a = 0; a < 4; a++) for (int b = 0; b < 4; b++) { float v = 0; for (int i = 0; i < C; i++) v += xs[a][i] * ws[b][i]; res[a][b] = v; }
#endif
            for (int a = 0; a < 4; a++) for (int b = 0; b < 4; b++)
                c->out[(size_t)(r0 + a) * OC + o + b] = res[a][b] + (c->bias ? c->bias[o + b] : 0.0f);
        }
    }
}
static void matmul_forward(float* out, const float* inp, const float* w, const float* bias, int N, int C, int OC) {
    MMCtx c = { .out = out, .inp = inp, .w = w, .bias = bias, .N = N, .C = C, .OC = OC };
    parallel_for(N / 4, auto_chunk(N / 4), mm_fwd_range, &c);
}
static void mm_bwd_inp(void* p, int s, int e) {
    MMCtx* c = p; int C = c->C, OC = c->OC;
    for (int r = s; r < e; r++) {
        const float* d = c->dout + (size_t)r * OC; float* dx = c->dinp + (size_t)r * C;
        for (int o = 0; o < OC; o++) { const float* w = c->w + (size_t)o * C; float g = d[o]; for (int i = 0; i < C; i++) dx[i] += w[i] * g; }
    }
}
static void mm_bwd_w(void* p, int s, int e) { // s,e index blocks of 4 output channels
    MMCtx* c = p; int C = c->C, OC = c->OC, N = c->N;
    for (int blk = s; blk < e; blk++) {
        int o = blk * 4;
        float* d0 = c->dw + (size_t)o * C; float* d1 = d0 + C; float* d2 = d1 + C; float* d3 = d2 + C;
        float b0 = 0, b1 = 0, b2 = 0, b3 = 0;
        for (int r = 0; r < N; r++) {
            const float* g = c->dout + (size_t)r * OC + o; const float* x = c->inp + (size_t)r * C;
            float g0 = g[0], g1 = g[1], g2 = g[2], g3 = g[3];
            b0 += g0; b1 += g1; b2 += g2; b3 += g3;
            for (int i = 0; i < C; i++) { float xi = x[i]; d0[i] += xi * g0; d1[i] += xi * g1; d2[i] += xi * g2; d3[i] += xi * g3; }
        }
        if (c->db) { c->db[o] += b0; c->db[o + 1] += b1; c->db[o + 2] += b2; c->db[o + 3] += b3; }
    }
}
static void matmul_backward(float* dinp, float* dw, float* db, const float* dout, const float* inp, const float* w, int N, int C, int OC) {
    MMCtx c = { .dinp = dinp, .dw = dw, .db = db, .dout = dout, .inp = inp, .w = w, .N = N, .C = C, .OC = OC };
    parallel_for(N, auto_chunk(N), mm_bwd_inp, &c);
    parallel_for(OC / 4, auto_chunk(OC / 4), mm_bwd_w, &c);
}

typedef struct { float *out, *preatt, *att, *inp, *dinp, *dpreatt, *datt, *dout; int B, T, C, NH; } AttCtx;
static void att_fwd_range(void* p, int s, int e) {
    AttCtx* c = p; int T = c->T, C = c->C, NH = c->NH, C3 = 3 * C, hs = C / NH; float scale = 1.0f / sqrtf(hs);
    for (int idx = s; idx < e; idx++) {
        int b = idx / (NH * T), h = (idx / T) % NH, t = idx % T;
        const float* q = c->inp + (size_t)(b * T + t) * C3 + h * hs;
        float* pre = c->preatt + ((size_t)(b * NH + h) * T + t) * T; float* at = c->att + ((size_t)(b * NH + h) * T + t) * T;
        float mx = -1e30f;
        for (int t2 = 0; t2 <= t; t2++) {
            const float* k = c->inp + (size_t)(b * T + t2) * C3 + h * hs + C;
            float v = 0; for (int i = 0; i < hs; i++) v += q[i] * k[i]; v *= scale;
            pre[t2] = v; if (v > mx) mx = v;
        }
        float sum = 0;
        for (int t2 = 0; t2 <= t; t2++) { float ev = expf(pre[t2] - mx); at[t2] = ev; sum += ev; }
        float inv = 1.0f / sum;
        for (int t2 = 0; t2 < T; t2++) at[t2] = t2 <= t ? at[t2] * inv : 0.0f;
        float* o = c->out + (size_t)(b * T + t) * C + h * hs;
        for (int i = 0; i < hs; i++) o[i] = 0;
        for (int t2 = 0; t2 <= t; t2++) {
            const float* v = c->inp + (size_t)(b * T + t2) * C3 + h * hs + 2 * C; float a = at[t2];
            for (int i = 0; i < hs; i++) o[i] += a * v[i];
        }
    }
}
static void attention_forward(float* out, float* preatt, float* att, float* inp, int B, int T, int C, int NH) {
    AttCtx c = { .out = out, .preatt = preatt, .att = att, .inp = inp, .B = B, .T = T, .C = C, .NH = NH };
    int n = B * NH * T; parallel_for(n, auto_chunk(n), att_fwd_range, &c);
}
static void att_bwd_range(void* p, int s, int e) { // one item per (b,h): disjoint writes
    AttCtx* c = p; int T = c->T, C = c->C, NH = c->NH, C3 = 3 * C, hs = C / NH; float scale = 1.0f / sqrtf(hs);
    for (int idx = s; idx < e; idx++) {
        int b = idx / NH, h = idx % NH;
        for (int t = 0; t < T; t++) {
            const float* at = c->att + ((size_t)(b * NH + h) * T + t) * T;
            float* dat = c->datt + ((size_t)(b * NH + h) * T + t) * T;
            float* dpre = c->dpreatt + ((size_t)(b * NH + h) * T + t) * T;
            const float* q = c->inp + (size_t)(b * T + t) * C3 + h * hs; float* dq = c->dinp + (size_t)(b * T + t) * C3 + h * hs;
            const float* d = c->dout + (size_t)(b * T + t) * C + h * hs;
            for (int t2 = 0; t2 <= t; t2++) {
                const float* v = c->inp + (size_t)(b * T + t2) * C3 + h * hs + 2 * C; float* dv = c->dinp + (size_t)(b * T + t2) * C3 + h * hs + 2 * C;
                float acc = 0; float a = at[t2];
                for (int i = 0; i < hs; i++) { acc += v[i] * d[i]; dv[i] += a * d[i]; }
                dat[t2] += acc;
            }
            float dot = 0; for (int t2 = 0; t2 <= t; t2++) dot += at[t2] * dat[t2];
            for (int t2 = 0; t2 <= t; t2++) dpre[t2] += at[t2] * (dat[t2] - dot);
            for (int t2 = 0; t2 <= t; t2++) {
                const float* k = c->inp + (size_t)(b * T + t2) * C3 + h * hs + C; float* dk = c->dinp + (size_t)(b * T + t2) * C3 + h * hs + C;
                float g = dpre[t2] * scale;
                for (int i = 0; i < hs; i++) { dq[i] += k[i] * g; dk[i] += q[i] * g; }
            }
        }
    }
}
static void attention_backward(float* dinp, float* dpreatt, float* datt, float* dout, float* inp, float* att, int B, int T, int C, int NH) {
    AttCtx c = { .dinp = dinp, .dpreatt = dpreatt, .datt = datt, .dout = dout, .inp = inp, .att = att, .B = B, .T = T, .C = C, .NH = NH };
    parallel_for(B * NH, 1, att_bwd_range, &c);
}

typedef struct { float *out, *inp, *dinp, *dout; } GCtx;
static void gelu_fwd_range(void* p, int s, int e) {
    GCtx* c = p;
    for (int i = s; i < e; i++) { float x = c->inp[i]; c->out[i] = 0.5f * x * (1.0f + erff(x * 0.70710678f)); }
}
static void gelu_bwd_range(void* p, int s, int e) {
    GCtx* c = p;
    for (int i = s; i < e; i++) {
        float x = c->inp[i]; float g = 0.5f * (1.0f + erff(x * 0.70710678f)) + x * 0.39894228f * expf(-0.5f * x * x);
        c->dinp[i] += g * c->dout[i];
    }
}
static void gelu_forward(float* out, float* inp, int N) { GCtx c = { .out = out, .inp = inp }; parallel_for(N, auto_chunk(N), gelu_fwd_range, &c); }
static void gelu_backward(float* dinp, float* inp, float* dout, int N) { GCtx c = { .dinp = dinp, .inp = inp, .dout = dout }; parallel_for(N, auto_chunk(N), gelu_bwd_range, &c); }

static void residual_forward(float* out, const float* a, const float* b, size_t N) { for (size_t i = 0; i < N; i++) out[i] = a[i] + b[i]; }
static void residual_backward(float* da, float* db, const float* dout, size_t N) { for (size_t i = 0; i < N; i++) { da[i] += dout[i]; db[i] += dout[i]; } }

static void softmax_forward(float* probs, const float* logits, int N, int V, int Vp) {
    for (int r = 0; r < N; r++) {
        const float* l = logits + (size_t)r * Vp; float* pr = probs + (size_t)r * Vp;
        float mx = -1e30f; for (int i = 0; i < V; i++) if (l[i] > mx) mx = l[i];
        float s = 0; for (int i = 0; i < V; i++) { pr[i] = expf(l[i] - mx); s += pr[i]; }
        for (int i = 0; i < V; i++) pr[i] /= s;
        for (int i = V; i < Vp; i++) pr[i] = 0;
    }
}

// ----------------------------------------------------------------------------
// model

typedef struct { int maxT, V, Vp, L, NH, C; } Config;
#define NPT 16
typedef struct { float *wte, *wpe, *ln1w, *ln1b, *qkvw, *qkvb, *attprojw, *attprojb, *ln2w, *ln2b, *fcw, *fcb, *fcprojw, *fcprojb, *lnfw, *lnfb; } Params;
#define NAT 23
typedef struct { float *encoded, *ln1, *ln1_mean, *ln1_rstd, *qkv, *atty, *preatt, *att, *attproj, *residual2, *ln2, *ln2_mean, *ln2_rstd,
                 *fch, *fch_gelu, *fcproj, *residual3, *lnf, *lnf_mean, *lnf_rstd, *logits, *probs, *losses; } Acts;

static void param_sizes(size_t* s, Config c) {
    size_t Vp = c.Vp, C = c.C, T = c.maxT, L = c.L;
    s[0] = Vp * C; s[1] = T * C; s[2] = L * C; s[3] = L * C; s[4] = L * 3 * C * C; s[5] = L * 3 * C; s[6] = L * C * C; s[7] = L * C;
    s[8] = L * C; s[9] = L * C; s[10] = L * 4 * C * C; s[11] = L * 4 * C; s[12] = L * C * 4 * C; s[13] = L * C; s[14] = C; s[15] = C;
}
static float* point_params(Params* p, size_t* s) {
    size_t n = 0; for (int i = 0; i < NPT; i++) n += s[i];
    float* mem = xmalloc(n * sizeof(float)); memset(mem, 0, n * sizeof(float));
    float** ptrs[] = { &p->wte, &p->wpe, &p->ln1w, &p->ln1b, &p->qkvw, &p->qkvb, &p->attprojw, &p->attprojb, &p->ln2w, &p->ln2b,
                       &p->fcw, &p->fcb, &p->fcprojw, &p->fcprojb, &p->lnfw, &p->lnfb };
    float* it = mem; for (int i = 0; i < NPT; i++) { *ptrs[i] = it; it += s[i]; }
    return mem;
}
static void act_sizes(size_t* s, Config c, int B, int T) {
    size_t C = c.C, NH = c.NH, L = c.L, Vp = c.Vp, Bs = B, Ts = T;
    s[0] = Bs * Ts * C; s[1] = L * Bs * Ts * C; s[2] = L * Bs * Ts; s[3] = L * Bs * Ts; s[4] = L * Bs * Ts * 3 * C; s[5] = L * Bs * Ts * C;
    s[6] = L * Bs * NH * Ts * Ts; s[7] = L * Bs * NH * Ts * Ts; s[8] = L * Bs * Ts * C; s[9] = L * Bs * Ts * C; s[10] = L * Bs * Ts * C;
    s[11] = L * Bs * Ts; s[12] = L * Bs * Ts; s[13] = L * Bs * Ts * 4 * C; s[14] = L * Bs * Ts * 4 * C; s[15] = L * Bs * Ts * C;
    s[16] = L * Bs * Ts * C; s[17] = Bs * Ts * C; s[18] = Bs * Ts; s[19] = Bs * Ts; s[20] = Bs * Ts * Vp; s[21] = Bs * Ts * Vp; s[22] = Bs * Ts;
}
static float* point_acts(Acts* a, size_t* s, size_t* total) {
    size_t n = 0; for (int i = 0; i < NAT; i++) n += s[i];
    float* mem = xmalloc(n * sizeof(float)); memset(mem, 0, n * sizeof(float));
    float** ptrs[] = { &a->encoded, &a->ln1, &a->ln1_mean, &a->ln1_rstd, &a->qkv, &a->atty, &a->preatt, &a->att, &a->attproj,
                       &a->residual2, &a->ln2, &a->ln2_mean, &a->ln2_rstd, &a->fch, &a->fch_gelu, &a->fcproj, &a->residual3,
                       &a->lnf, &a->lnf_mean, &a->lnf_rstd, &a->logits, &a->probs, &a->losses };
    float* it = mem; for (int i = 0; i < NAT; i++) { *ptrs[i] = it; it += s[i]; }
    *total = n; return mem;
}

typedef struct {
    Config cfg; Params p, g; size_t psz[NPT]; size_t nparams; float *pmem, *gmem, *m, *v;
    Acts a, ga; size_t asz[NAT]; size_t nacts; float *amem, *gamem; int B, T; int *inputs, *targets; float loss;
    float pdrop; int training; float *dm_enc, *dm_ap, *dm_fp; // residual-path dropout masks (0 or 1/(1-p))
} GPT;

static uint64_t rng = 1337;
static uint32_t rand_u32(uint64_t* s) { *s ^= *s >> 12; *s ^= *s << 25; *s ^= *s >> 27; return (*s * 0x2545F4914F6CDD1Dull) >> 32; }
static float rand_f32(uint64_t* s) { return (rand_u32(s) >> 8) / 16777216.0f; }
static float rand_normal(uint64_t* s) { float u1 = rand_f32(s) + 1e-7f, u2 = rand_f32(s); return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2); }

static void gpt_init(GPT* m, Config cfg, int B, int T) {
    m->cfg = cfg; param_sizes(m->psz, cfg);
    m->nparams = 0; for (int i = 0; i < NPT; i++) m->nparams += m->psz[i];
    m->pmem = point_params(&m->p, m->psz); m->gmem = point_params(&m->g, m->psz);
    m->m = calloc(m->nparams, sizeof(float)); m->v = calloc(m->nparams, sizeof(float));
    // nanoGPT init: N(0, 0.02); residual projections N(0, 0.02/sqrt(2L)); LN weight 1, biases 0
    float std = 0.02f, pstd = 0.02f / sqrtf(2.0f * cfg.L);
    for (size_t i = 0; i < (size_t)cfg.V * cfg.C; i++) m->p.wte[i] = std * rand_normal(&rng); // padded rows stay 0
    for (size_t i = 0; i < m->psz[1]; i++) m->p.wpe[i] = std * rand_normal(&rng);
    for (size_t i = 0; i < m->psz[4]; i++) m->p.qkvw[i] = std * rand_normal(&rng);
    for (size_t i = 0; i < m->psz[6]; i++) m->p.attprojw[i] = pstd * rand_normal(&rng);
    for (size_t i = 0; i < m->psz[10]; i++) m->p.fcw[i] = std * rand_normal(&rng);
    for (size_t i = 0; i < m->psz[12]; i++) m->p.fcprojw[i] = pstd * rand_normal(&rng);
    for (size_t i = 0; i < m->psz[2]; i++) { m->p.ln1w[i] = 1; m->p.ln2w[i] = 1; }
    for (int i = 0; i < cfg.C; i++) m->p.lnfw[i] = 1;
    m->B = B; m->T = T; act_sizes(m->asz, cfg, B, T);
    m->amem = point_acts(&m->a, m->asz, &m->nacts); m->gamem = point_acts(&m->ga, m->asz, &m->nacts);
    m->inputs = xmalloc(B * T * sizeof(int)); m->targets = xmalloc(B * T * sizeof(int));
    m->pdrop = 0; m->training = 0; m->dm_enc = m->dm_ap = m->dm_fp = NULL;
}
static uint64_t drop_rng = 99;
static void drop_apply(float* x, float* mask, size_t n, float p) { // forward: draw mask, scale in place
    float keep = 1.0f / (1.0f - p);
    for (size_t i = 0; i < n; i++) { mask[i] = rand_f32(&drop_rng) < p ? 0.0f : keep; x[i] *= mask[i]; }
}
static void drop_back(float* dx, const float* mask, size_t n) { for (size_t i = 0; i < n; i++) dx[i] *= mask[i]; }

// forward with B<=m->B, T<=m->T (smaller shapes reuse the same buffers; backward needs the full shape)
static void gpt_forward(GPT* m, const int* inputs, const int* targets, int B, int T) {
    int V = m->cfg.V, Vp = m->cfg.Vp, L = m->cfg.L, NH = m->cfg.NH, C = m->cfg.C, N = B * T;
    Params p = m->p; Acts a = m->a;
    memcpy(m->inputs, inputs, N * sizeof(int)); if (targets) memcpy(m->targets, targets, N * sizeof(int));
    encoder_forward(a.encoded, inputs, p.wte, p.wpe, B, T, C);
    int drop = m->training && m->pdrop > 0;
    if (drop) drop_apply(a.encoded, m->dm_enc, (size_t)N * C, m->pdrop);
    float* res;
    for (int l = 0; l < L; l++) {
        res = l == 0 ? a.encoded : a.residual3 + (size_t)(l - 1) * N * C;
        float *ln1 = a.ln1 + (size_t)l * N * C, *ln1m = a.ln1_mean + (size_t)l * N, *ln1r = a.ln1_rstd + (size_t)l * N, *qkv = a.qkv + (size_t)l * N * 3 * C,
              *atty = a.atty + (size_t)l * N * C, *pre = a.preatt + (size_t)l * B * NH * T * T, *att = a.att + (size_t)l * B * NH * T * T,
              *ap = a.attproj + (size_t)l * N * C, *r2 = a.residual2 + (size_t)l * N * C, *ln2 = a.ln2 + (size_t)l * N * C, *ln2m = a.ln2_mean + (size_t)l * N,
              *ln2r = a.ln2_rstd + (size_t)l * N, *fch = a.fch + (size_t)l * N * 4 * C, *fg = a.fch_gelu + (size_t)l * N * 4 * C,
              *fp = a.fcproj + (size_t)l * N * C, *r3 = a.residual3 + (size_t)l * N * C;
        layernorm_forward(ln1, ln1m, ln1r, res, p.ln1w + l * C, p.ln1b + l * C, N, C);
        matmul_forward(qkv, ln1, p.qkvw + (size_t)l * 3 * C * C, p.qkvb + l * 3 * C, N, C, 3 * C);
        attention_forward(atty, pre, att, qkv, B, T, C, NH);
        matmul_forward(ap, atty, p.attprojw + (size_t)l * C * C, p.attprojb + l * C, N, C, C);
        if (drop) drop_apply(ap, m->dm_ap + (size_t)l * N * C, (size_t)N * C, m->pdrop);
        residual_forward(r2, res, ap, (size_t)N * C);
        layernorm_forward(ln2, ln2m, ln2r, r2, p.ln2w + l * C, p.ln2b + l * C, N, C);
        matmul_forward(fch, ln2, p.fcw + (size_t)l * 4 * C * C, p.fcb + l * 4 * C, N, C, 4 * C);
        gelu_forward(fg, fch, N * 4 * C);
        matmul_forward(fp, fg, p.fcprojw + (size_t)l * C * 4 * C, p.fcprojb + l * C, N, 4 * C, C);
        if (drop) drop_apply(fp, m->dm_fp + (size_t)l * N * C, (size_t)N * C, m->pdrop);
        residual_forward(r3, r2, fp, (size_t)N * C);
    }
    res = a.residual3 + (size_t)(L - 1) * N * C;
    layernorm_forward(a.lnf, a.lnf_mean, a.lnf_rstd, res, p.lnfw, p.lnfb, N, C);
    matmul_forward(a.logits, a.lnf, p.wte, NULL, N, C, Vp);
    softmax_forward(a.probs, a.logits, N, V, Vp);
    if (targets) {
        double s = 0; for (int i = 0; i < N; i++) { float l = -logf(a.probs[(size_t)i * Vp + targets[i]] + 1e-30f); a.losses[i] = l; s += l; }
        m->loss = (float)(s / N);
    } else m->loss = -1;
}

static void gpt_backward(GPT* m) {
    int B = m->B, T = m->T, V = m->cfg.V, Vp = m->cfg.Vp, L = m->cfg.L, NH = m->cfg.NH, C = m->cfg.C, N = B * T;
    memset(m->gmem, 0, m->nparams * sizeof(float)); memset(m->gamem, 0, m->nacts * sizeof(float));
    Params p = m->p, g = m->g; Acts a = m->a, ga = m->ga;
    float dl = 1.0f / N;
    for (int r = 0; r < N; r++) {
        float* dlog = ga.logits + (size_t)r * Vp; const float* pr = a.probs + (size_t)r * Vp; int ix = m->targets[r];
        for (int i = 0; i < V; i++) dlog[i] = (pr[i] - (i == ix ? 1.0f : 0.0f)) * dl;
    }
    matmul_backward(ga.lnf, g.wte, NULL, ga.logits, a.lnf, p.wte, N, C, Vp);
    float* res = a.residual3 + (size_t)(L - 1) * N * C; float* dres = ga.residual3 + (size_t)(L - 1) * N * C;
    layernorm_backward(dres, g.lnfw, g.lnfb, ga.lnf, res, p.lnfw, a.lnf_mean, a.lnf_rstd, N, C);
    for (int l = L - 1; l >= 0; l--) {
        res = l == 0 ? a.encoded : a.residual3 + (size_t)(l - 1) * N * C;
        dres = l == 0 ? ga.encoded : ga.residual3 + (size_t)(l - 1) * N * C;
        size_t o1 = (size_t)l * N * C, o3 = o1 * 3, o4 = o1 * 4, oa = (size_t)l * B * NH * T * T, om = (size_t)l * N;
        residual_backward(ga.residual2 + o1, ga.fcproj + o1, ga.residual3 + o1, (size_t)N * C);
        if (m->pdrop > 0) drop_back(ga.fcproj + o1, m->dm_fp + o1, (size_t)N * C);
        matmul_backward(ga.fch_gelu + o4, g.fcprojw + (size_t)l * C * 4 * C, g.fcprojb + l * C, ga.fcproj + o1, a.fch_gelu + o4, p.fcprojw + (size_t)l * C * 4 * C, N, 4 * C, C);
        gelu_backward(ga.fch + o4, a.fch + o4, ga.fch_gelu + o4, N * 4 * C);
        matmul_backward(ga.ln2 + o1, g.fcw + (size_t)l * 4 * C * C, g.fcb + l * 4 * C, ga.fch + o4, a.ln2 + o1, p.fcw + (size_t)l * 4 * C * C, N, C, 4 * C);
        layernorm_backward(ga.residual2 + o1, g.ln2w + l * C, g.ln2b + l * C, ga.ln2 + o1, a.residual2 + o1, p.ln2w + l * C, a.ln2_mean + om, a.ln2_rstd + om, N, C);
        residual_backward(dres, ga.attproj + o1, ga.residual2 + o1, (size_t)N * C);
        if (m->pdrop > 0) drop_back(ga.attproj + o1, m->dm_ap + o1, (size_t)N * C);
        matmul_backward(ga.atty + o1, g.attprojw + (size_t)l * C * C, g.attprojb + l * C, ga.attproj + o1, a.atty + o1, p.attprojw + (size_t)l * C * C, N, C, C);
        attention_backward(ga.qkv + o3, ga.preatt + oa, ga.att + oa, ga.atty + o1, a.qkv + o3, a.att + oa, B, T, C, NH);
        matmul_backward(ga.ln1 + o1, g.qkvw + (size_t)l * 3 * C * C, g.qkvb + l * 3 * C, ga.qkv + o3, a.ln1 + o1, p.qkvw + (size_t)l * 3 * C * C, N, C, 3 * C);
        layernorm_backward(dres, g.ln1w + l * C, g.ln1b + l * C, ga.ln1 + o1, res, p.ln1w + l * C, a.ln1_mean + om, a.ln1_rstd + om, N, C);
    }
    if (m->pdrop > 0) drop_back(ga.encoded, m->dm_enc, (size_t)N * C);
    encoder_backward(g.wte, g.wpe, ga.encoded, m->inputs, B, T, C);
}

// AdamW, decay only 2D tensors (wte, wpe, qkvw, attprojw, fcw, fcprojw), grad clip by global norm
static float gpt_update(GPT* m, float lr, float b1, float b2, float eps, float wd, float clip, int t) {
    double ss = 0; for (size_t i = 0; i < m->nparams; i++) ss += (double)m->gmem[i] * m->gmem[i];
    float norm = (float)sqrt(ss), sc = (clip > 0 && norm > clip) ? clip / norm : 1.0f;
    float c1 = 1.0f - powf(b1, t), c2 = 1.0f - powf(b2, t);
    static const int decay[NPT] = { 1, 1, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0 };
    size_t off = 0;
    for (int k = 0; k < NPT; k++) {
        float wdk = decay[k] ? wd : 0.0f;
        for (size_t j = 0; j < m->psz[k]; j++) {
            size_t i = off + j; float gr = m->gmem[i] * sc;
            float mm = b1 * m->m[i] + (1 - b1) * gr, vv = b2 * m->v[i] + (1 - b2) * gr * gr;
            m->m[i] = mm; m->v[i] = vv;
            m->pmem[i] -= lr * ((mm / c1) / (sqrtf(vv / c2) + eps) + wdk * m->pmem[i]);
        }
        off += m->psz[k];
    }
    return norm;
}

