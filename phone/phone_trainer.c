/* One phone in our network. Speaks the same messages as ../trainer.py: gets a slice of the shared AI, trains it, sends back what changed.
   No root, no app: runs from adb. Build: see README.md in this folder. */
#include "gpt_core.h"
#include <sys/socket.h>
#include <sys/time.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <signal.h>

// ---- SHA-256 and HMAC, for the password check ----
static const uint32_t K[64] = {0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
#define ROR(x, n) ((x) >> (n) | (x) << (32 - (n)))
static void sha256(const uint8_t* d, size_t n, uint8_t* out) {
    uint32_t h[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19}; size_t total = (n + 9 + 63) / 64 * 64; uint8_t* b = calloc(total, 1);
    memcpy(b, d, n); b[n] = 0x80; for (int i = 0; i < 8; i++) b[total - 1 - i] = (uint8_t)((uint64_t)n * 8 >> (8 * i));
    for (size_t o = 0; o < total; o += 64) {
        uint32_t w[64], s[8]; for (int i = 0; i < 16; i++) w[i] = (uint32_t)b[o + 4 * i] << 24 | b[o + 4 * i + 1] << 16 | b[o + 4 * i + 2] << 8 | b[o + 4 * i + 3];
        for (int i = 16; i < 64; i++) w[i] = w[i - 16] + (ROR(w[i - 15], 7) ^ ROR(w[i - 15], 18) ^ w[i - 15] >> 3) + w[i - 7] + (ROR(w[i - 2], 17) ^ ROR(w[i - 2], 19) ^ w[i - 2] >> 10);
        memcpy(s, h, 32);
        for (int i = 0; i < 64; i++) {
            uint32_t t1 = s[7] + (ROR(s[4], 6) ^ ROR(s[4], 11) ^ ROR(s[4], 25)) + ((s[4] & s[5]) ^ (~s[4] & s[6])) + K[i] + w[i], t2 = (ROR(s[0], 2) ^ ROR(s[0], 13) ^ ROR(s[0], 22)) + ((s[0] & s[1]) ^ (s[0] & s[2]) ^ (s[1] & s[2]));
            memmove(s + 1, s, 28); s[4] += t1; s[0] = t1 + t2;
        }
        for (int i = 0; i < 8; i++) h[i] += s[i];
    }
    for (int i = 0; i < 32; i++) out[i] = h[i / 4] >> (24 - 8 * (i % 4)); free(b);
}
static void proof(const char* key, const char* msg, char* hex) {
    uint8_t k[64] = {0}, in[64 + 128], out[96], d[32]; size_t kl = strlen(key), ml = strlen(msg); if (ml > 128) ml = 128;
    if (kl > 64) sha256((const uint8_t*)key, kl, k); else memcpy(k, key, kl);
    for (int i = 0; i < 64; i++) { in[i] = k[i] ^ 0x36; out[i] = k[i] ^ 0x5c; }
    memcpy(in + 64, msg, ml); sha256(in, 64 + ml, d); memcpy(out + 64, d, 32); sha256(out, 96, d); for (int i = 0; i < 32; i++) sprintf(hex + 2 * i, "%02x", d[i]);
}

// ---- messages ----
#define MAX_HEAD 65536
static int sock = -1;
static int io_all(int wr, void* p, size_t n) { char* c = p; while (n) { ssize_t k = wr ? send(sock, c, n, 0) : recv(sock, c, n, 0); if (k <= 0) return 0; c += k; n -= k; } return 1; }
static int put(const char* head, const void* body, size_t n) { uint32_t l = htonl(strlen(head)); return io_all(1, &l, 4) && io_all(1, (void*)head, strlen(head)) && (!n || io_all(1, (void*)body, n)); }
static const char* field(const char* h, const char* key) { char k[64]; snprintf(k, sizeof k, "\"%s\": ", key); const char* p = strstr(h, k); return p ? p + strlen(k) : NULL; }
static double num(const char* h, const char* key, double none) { const char* p = field(h, key); return p ? atof(p) : none; }
static int is(const char* h, const char* key, const char* v) { const char* p = field(h, key); return p && !strncmp(p, v, strlen(v)); }
static char head[MAX_HEAD + 1]; static uint8_t* body; static size_t cap, got;
static int get(size_t limit) {
    uint32_t l; if (!io_all(0, &l, 4) || (l = ntohl(l)) > MAX_HEAD || !io_all(0, head, l)) return 0; head[l] = 0;
    double n = num(head, "len", -1); if (n < 0 || n > (double)limit) return 0; got = (size_t)n;
    if (got > cap) { free(body); body = xmalloc(got); cap = got; } return !got || io_all(0, body, got);
}

// ---- our tensor order (PyTorch's, layer by layer) against the phone model's order (grouped by kind) ----
typedef struct { float *p, *g; size_t n; } Part;
static Part parts[128]; static int nparts; static size_t total;
static void add_part(float* p, float* g, size_t n) { parts[nparts++] = (Part){ p, g, n }; total += n; }
static void map_parts(GPT* m) {
    size_t C = m->cfg.C, CC = C * C; Params p = m->p, g = m->g; nparts = 0; total = 0;
    add_part(p.wte, g.wte, m->cfg.V * C); add_part(p.wpe, g.wpe, m->cfg.maxT * C);
    for (int l = 0; l < m->cfg.L; l++) {
        add_part(p.ln1w + l * C, g.ln1w + l * C, C); add_part(p.qkvw + l * 3 * CC, g.qkvw + l * 3 * CC, 3 * CC); add_part(p.attprojw + l * CC, g.attprojw + l * CC, CC);
        add_part(p.ln2w + l * C, g.ln2w + l * C, C); add_part(p.fcw + l * 4 * CC, g.fcw + l * 4 * CC, 4 * CC); add_part(p.fcprojw + l * 4 * CC, g.fcprojw + l * 4 * CC, 4 * CC);
    }
    add_part(p.lnfw, g.lnfw, C);
}
static void copy_out(float* v) { for (int i = 0; i < nparts; i++) { memcpy(v, parts[i].p, parts[i].n * 4); v += parts[i].n; } }
static void copy_in(const float* v) { for (int i = 0; i < nparts; i++) { memcpy(parts[i].p, v, parts[i].n * 4); v += parts[i].n; } }
static void no_bias(GPT* m) { // our model has no biases, so they must stay zero
    size_t off = 0; for (int k = 0; k < NPT; k++) { if (k == 3 || k == 5 || k == 7 || k == 9 || k == 11 || k == 13 || k == 15) memset(m->gmem + off, 0, m->psz[k] * 4); off += m->psz[k]; }
}
static int decode_add(float* v, int f32, int replace) {
    if (got != (f32 ? total * 4 : total + 4 * nparts)) return 0; size_t at = 0; const float* s = (const float*)body; const int8_t* q = (const int8_t*)body + 4 * nparts;
    for (int i = 0; i < nparts; i++) for (size_t j = 0; j < parts[i].n; j++, at++) { float x = f32 ? s[at] : q[at] * s[i]; v[at] = replace ? x : v[at] + x; } return 1;
}

static int sensor(const char* name) { char p[128]; snprintf(p, sizeof p, "/sys/class/power_supply/battery/%s", name); FILE* f = fopen(p, "r"); int v = -1; if (f) { if (fscanf(f, "%d", &v) != 1) v = -1; fclose(f); } return v; }
static uint16_t* text; static size_t ntext; static int32_t* fixed_ix; static size_t nfixed, at_ix; static uint64_t data_rng;
static void* slurp(const char* path, size_t* n) { FILE* f = fopen(path, "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); } fseek(f, 0, SEEK_END); *n = ftell(f); rewind(f); void* b = xmalloc(*n); if (fread(b, 1, *n, f) != *n) exit(1); fclose(f); return b; }

static GPT m; static int ready; static float *base, *err, *work; static uint8_t* outb; static int adam_t;
static const char *host = "127.0.0.1", *name = "phone", *tok = ""; static int port, heads, steps = 0, maxtemp = 42, batch = 0;

static int session(void) { // 1 = finished, 0 = link lost
    sock = socket(AF_INET, SOCK_STREAM, 0); struct sockaddr_in a = { .sin_family = AF_INET, .sin_port = htons(port) }; int one = 1;
    if (inet_pton(AF_INET, host, &a.sin_addr) != 1) { fprintf(stderr, "host must be a number address\n"); exit(1); }
    struct timeval tv = { 20, 0 }, none = { 0, 0 }; setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv); setsockopt(sock, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    if (connect(sock, (void*)&a, sizeof a) || !get(0)) return 0;
    char nonce[129] = "", hex[65], h[512]; const char* q = field(head, "nonce"); if (!q || sscanf(q, "\"%128[^\"]\"", nonce) != 1) return 0; proof(tok, nonce, hex);
    snprintf(h, sizeof h, "{\"name\": \"%s\", \"proof\": \"%s\", \"heads\": %d, \"top\": 0, \"len\": 0}", name, hex, heads); if (!put(h, NULL, 0)) return 0;
    setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &none, sizeof none); setsockopt(sock, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof one);
    if (!get(512u << 20)) return 0; if (is(head, "done", "true")) return 1;
    static const struct { const char* s; int L, H, C, T, B; } Z[] = { {"\"tiny\"", 2, 2, 32, 32, 8}, {"\"small\"", 4, 4, 128, 64, 12}, {"\"full\"", 6, 6, 384, 256, 64} };
    int z = -1; for (int i = 0; i < 3; i++) if (is(head, "size", Z[i].s)) z = i;
    int H = num(head, "local_steps", 0), f32 = is(head, "fmt", "\"f32\""); double lr = num(head, "lr", 0), all = num(head, "total_steps", 0);
    if (z < 0 || !is(head, "mode", "\"local\"") || (!f32 && !is(head, "fmt", "\"int8\"")) || H < 1) { fprintf(stderr, "coordinator settings not supported\n"); exit(1); }
    int hd = heads ? heads : Z[z].H, n = steps && steps < H ? steps : H, B = batch ? batch : Z[z].B, T = Z[z].T;
    if (!ready) {
        Config c = { .maxT = T, .V = 65, .Vp = 68, .L = Z[z].L, .NH = hd, .C = Z[z].C / Z[z].H * hd }; gpt_init(&m, c, B, T); map_parts(&m); ready = 1;
        base = xmalloc(total * 4); work = xmalloc(total * 4); err = calloc(total, 4); outb = xmalloc(total * 4 + 4 * nparts); data_rng = (uint64_t)num(head, "seed", 1) * 2654435761u + (uint64_t)num(head, "id", 0) * 7919 + 1;
        printf("training %zu numbers, %d steps per round\n", total, n); fflush(stdout);
    }
    int *x = xmalloc(B * T * 4), *y = xmalloc(B * T * 4), done = 0;
    for (;;) {
        if (is(head, "kind", "\"model\"")) { if (is(head, "done", "true")) { done = 1; break; } if (!decode_add(base, 1, 1)) break; } else if (!decode_add(base, f32, 0)) break;
        copy_in(base); if (is(head, "done", "true")) { done = 1; break; }
        while (sensor("temp") > maxtemp * 10) { printf("too hot, waiting\n"); fflush(stdout); sleep(15); }
        int r = num(head, "round", 0); double t0 = now_s(), ls = 0;
        for (int i = 0; i < n; i++) {
            for (int b = 0; b < B; b++) { size_t s = fixed_ix ? (size_t)fixed_ix[at_ix++ % nfixed] : (size_t)((((uint64_t)rand_u32(&data_rng) << 32) | rand_u32(&data_rng)) % (ntext - T - 1)); for (int t = 0; t < T; t++) { x[b * T + t] = text[s + t]; y[b * T + t] = text[s + t + 1]; } }
            double st = r * (double)H + i * H / n, rate = st < 100 ? lr * (st + 1) / 101 : lr / 10 + 0.5 * (1 + cos(M_PI * fmin(1, (st - 100) / fmax(1, all - 100)))) * (lr - lr / 10);
            gpt_forward(&m, x, y, B, T); gpt_backward(&m); no_bias(&m); gpt_update(&m, rate, 0.9f, 0.99f, 1e-8f, 0.1f, 1.0f, ++adam_t); ls += m.loss;
        }
        double train = now_s() - t0; copy_out(work); size_t at = 0, len = f32 ? total * 4 : total + 4 * nparts; float* sc = (float*)outb; int8_t* qb = (int8_t*)outb + 4 * nparts;
        for (int i = 0; i < nparts; i++) {
            size_t s = at; float mx = 0; for (size_t j = 0; j < parts[i].n; j++, at++) { work[at] += err[at] - base[at]; float v = fabsf(work[at]); if (v > mx) mx = v; }
            if (f32) { memcpy(outb + s * 4, work + s, parts[i].n * 4); continue; }
            sc[i] = mx > 0 ? mx / 127 : 1; for (size_t j = s; j < at; j++) { qb[j] = (int8_t)rintf(work[j] / sc[i]); err[j] = work[j] - qb[j] * sc[i]; }
        }
        snprintf(h, sizeof h, "{\"round\": %d, \"steps\": %d, \"loss\": %.5f, \"len\": %zu}", r, n, ls / n, len); t0 = now_s(); if (!put(h, outb, len) || !get(512u << 20)) break;
        printf("round %d loss %.4f train %.2f s wait %.2f s temp %.1f battery %d%% current %d mA\n", r, ls / n, train, now_s() - t0, sensor("temp") / 10.0, sensor("capacity"), sensor("current_now")); fflush(stdout);
    }
    free(x); free(y); return done;
}
static void bench(int n, int threads) { // times one training step of the small model against one forward pass of the 10.7M teacher, both batch 12 x 64
    pool_init(threads); int B = 12, T = 64, *x = xmalloc(B * T * 4), *y = xmalloc(B * T * 4); uint64_t r = 7; for (int i = 0; i < B * T; i++) { x[i] = rand_u32(&r) % 65; y[i] = rand_u32(&r) % 65; }
    GPT s, t; gpt_init(&s, (Config){ .maxT = 64, .V = 65, .Vp = 68, .L = 4, .NH = 4, .C = 128 }, B, T); gpt_init(&t, (Config){ .maxT = 256, .V = 65, .Vp = 68, .L = 6, .NH = 6, .C = 384 }, B, T);
    for (int rep = 0; rep < 3; rep++) {
        double a = now_s(); for (int i = 0; i < n; i++) { gpt_forward(&s, x, y, B, T); gpt_backward(&s); gpt_update(&s, 1e-4f, 0.9f, 0.99f, 1e-8f, 0.1f, 1.0f, i + 1); } double train = (now_s() - a) / n;
        a = now_s(); for (int i = 0; i < n; i++) gpt_forward(&t, x, y, B, T); double teach = (now_s() - a) / n;
        printf("small model training step %.1f ms; teacher forward %.1f ms; ratio %.2f; temp %.1f C\n", train * 1e3, teach * 1e3, teach / train, sensor("temp") / 10.0); fflush(stdout);
    }
}
int main(int argc, char** argv) {
    const char *data = "train.bin", *ixf = NULL; int threads = 4; signal(SIGPIPE, SIG_IGN); if (getenv("NETWORK_TOKEN")) tok = getenv("NETWORK_TOKEN");
    for (int i = 1; i + 1 < argc; i += 2) {
        const char *k = argv[i], *v = argv[i + 1];
        if (!strcmp(k, "--host")) host = v; else if (!strcmp(k, "--port")) port = atoi(v); else if (!strcmp(k, "--heads")) heads = atoi(v); else if (!strcmp(k, "--steps")) steps = atoi(v);
        else if (!strcmp(k, "--threads")) threads = atoi(v); else if (!strcmp(k, "--data")) data = v; else if (!strcmp(k, "--maxtemp")) maxtemp = atoi(v); else if (!strcmp(k, "--ix")) ixf = v; else if (!strcmp(k, "--batch")) batch = atoi(v); else if (!strcmp(k, "--bench")) { bench(atoi(v), threads); return 0; }
        else { fprintf(stderr, "unknown option %s\n", k); return 1; }
    }
    text = slurp(data, &ntext); ntext /= 2; if (ixf) { fixed_ix = slurp(ixf, &nfixed); nfixed /= 4; } pool_init(threads); double give_up = now_s() + 30;
    for (;;) { double t = now_s(); int ok = session(); close(sock); if (ok) { printf("finished\n"); return 0; } if (now_s() - t > 5) give_up = now_s() + 30; if (now_s() > give_up) { fprintf(stderr, "could not reach the coordinator\n"); return 1; } usleep(500000); }
}
