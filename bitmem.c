/*
 * The first prototype, trained with evolution strategies. The PyTorch code in
 * py/bitmem/ replaced it; README.md names the main model.
 *
 * bitmem.c — a recurrent model whose ONLY memory is a variable-length list of
 * bit-packed chunks (uint16_t). No hidden vector survives between steps.
 *
 * Each step:
 *   1. READ    : the input token queries the chunks with attention.
 *   2. PREDICT : a small MLP produces a prediction (scored only on GET tokens).
 *   3. KEEP    : every existing chunk gets a hard keep/delete decision.
 *   4. APPEND  : the model may append one new 16-bit chunk it writes itself.
 *
 * All decisions are hard (real bits, real deletes), so training uses
 * evolution strategies (ES) instead of backprop: no train/inference mismatch.
 *
 * Task ("key-value store"): K keys, NV values.
 *   SET(k,v) tokens write a fact, GET(k) asks for the latest value of k,
 *   NOISE tokens are irrelevant. Facts can be overwritten. A good model keeps
 *   ~K chunks no matter how long the sequence is.
 *
 * Build: gcc -O3 -march=native -fopenmp bitmem.c -o bitmem -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif

/* ---- task ---- */
#define K       4                    /* number of keys            */
#define NV      4                    /* number of values          */
#define NNOISE  4                    /* number of noise tokens    */
#define TOK_SET(k, v) ((k) * NV + (v))
#define TOK_GET(k)    (K * NV + (k))
#define TOK_NOISE(i)  (K * NV + K + (i))
#define V       (K * NV + K + NNOISE)

/* ---- model ---- */
#define D     16                     /* token embedding size      */
#define B     16                     /* bits per memory chunk     */
#define H     32                     /* hidden size (per step only!) */
#define MAXC  64                     /* hard cap on chunk count   */
typedef uint16_t chunk_t;            /* B must match              */

/* parameter layout inside one flat float array */
enum {
    O_E  = 0,                        /* V x D   token embeddings          */
    O_WQ = O_E  + V * D,             /* B x D   read query                */
    O_W1 = O_WQ + B * D,             /* H x (D+B)                         */
    O_B1 = O_W1 + H * (D + B),
    O_WO = O_B1 + H,                 /* NV x H  output                    */
    O_BO = O_WO + NV * H,
    O_WK = O_BO + NV,                /* B x D   keep/delete query         */
    O_BK = O_WK + B * D,
    O_WA = O_BK + 1,                 /* D+B     append gate  (from token + read) */
    O_BA = O_WA + D + B,
    O_WC = O_BA + 1,                 /* B x (D+B) bits of the new chunk       */
    O_BC = O_WC + B * (D + B),
    NP   = O_BC + B
};

/* ---- rng ---- */
static inline uint64_t splitmix(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
static inline float urand(uint64_t *s) { return (splitmix(s) >> 40) * (1.0f / 16777216.0f); }
static inline float nrand(uint64_t *s) {
    float u1 = urand(s) + 1e-7f, u2 = urand(s);
    return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
}

/* ---- episodes ---- */
typedef struct { int len; int *tok; int *tgt; } Episode;   /* tgt = -1 unless GET */

/* mode 0: mixed stream; mode 1: set all keys, long gap of noise, then query all */
static void gen_episode(Episode *ep, uint64_t seed, int len, int mode) {
    uint64_t s = seed;
    int val[K], isset[K] = {0};
    if (mode == 0) {
        for (int t = 0; t < len; t++) {
            float u = urand(&s);
            int nset = 0; for (int k = 0; k < K; k++) nset += isset[k];
            if (u < 0.15f) {
                int k = splitmix(&s) % K, v = splitmix(&s) % NV;
                val[k] = v; isset[k] = 1;
                ep->tok[t] = TOK_SET(k, v); ep->tgt[t] = -1;
            } else if (u < 0.30f && nset > 0) {
                int k; do k = splitmix(&s) % K; while (!isset[k]);
                ep->tok[t] = TOK_GET(k); ep->tgt[t] = val[k];
            } else {
                ep->tok[t] = TOK_NOISE(splitmix(&s) % NNOISE); ep->tgt[t] = -1;
            }
        }
    } else {
        /* len = gap length; total = 2K (sets incl. overwrites) + gap + K gets */
        int t = 0;
        for (int i = 0; i < 2 * K; i++) {
            int k = (i < K) ? i : (int)(splitmix(&s) % K), v = splitmix(&s) % NV;
            val[k] = v;
            ep->tok[t] = TOK_SET(k, v); ep->tgt[t++] = -1;
        }
        for (int i = 0; i < len; i++) { ep->tok[t] = TOK_NOISE(splitmix(&s) % NNOISE); ep->tgt[t++] = -1; }
        for (int k = 0; k < K; k++) { ep->tok[t] = TOK_GET(k); ep->tgt[t++] = val[k]; }
        ep->len = t;
        return;
    }
    ep->len = len;
}

/* ---- the model ---- */
typedef struct {
    double logp; int ngets, correct; double memsum; int memmax; int steps;
    long appends, noise_steps, noise_appends, capped;  /* write statistics */
} Stats;

static inline float dotf(const float *a, const float *b, int n) {
    float s = 0; for (int i = 0; i < n; i++) s += a[i] * b[i]; return s;
}
/* bit j of chunk -> +1 / -1 */
#define BITPM(c, j) ((((c) >> (j)) & 1) ? 1.0f : -1.0f)

static void run_episode(const float *P, const Episode *ep, Stats *st, int verbose) {
    chunk_t mem[MAXC + 1];
    float pm[MAXC + 1][B];            /* bit j of mem[i] as +1 / -1, cached at append time */
    int n = 0;
    for (int t = 0; t < ep->len; t++) {
        int x = ep->tok[t];
        const float *e = P + O_E + x * D;

        /* 1. READ: attention over chunks */
        float q[B], r[B] = {0};
        for (int j = 0; j < B; j++) q[j] = dotf(P + O_WQ + j * D, e, D);
        if (n > 0) {
            float sc[MAXC], mx = -1e30f, z = 0;
            for (int i = 0; i < n; i++) {
                float s = 0;
                for (int j = 0; j < B; j++) s += pm[i][j] * q[j];
                sc[i] = s * 0.25f; if (sc[i] > mx) mx = sc[i];
            }
            for (int i = 0; i < n; i++) { sc[i] = expf(sc[i] - mx); z += sc[i]; }
            for (int i = 0; i < n; i++) {
                float a = sc[i] / z;
                for (int j = 0; j < B; j++) r[j] += a * pm[i][j];
            }
        }

        /* 2. hidden (lives for this step only) + PREDICT */
        float in[D + B], h[H];
        memcpy(in, e, sizeof(float) * D); memcpy(in + D, r, sizeof(float) * B);
        for (int k = 0; k < H; k++) h[k] = tanhf(dotf(P + O_W1 + k * (D + B), in, D + B) + P[O_B1 + k]);
        if (ep->tgt[t] >= 0) {
            float lg[NV], mx = -1e30f, z = 0; int am = 0;
            for (int v = 0; v < NV; v++) { lg[v] = dotf(P + O_WO + v * H, h, H) + P[O_BO + v]; if (lg[v] > mx) { mx = lg[v]; am = v; } }
            for (int v = 0; v < NV; v++) z += expf(lg[v] - mx);
            st->logp += lg[ep->tgt[t]] - mx - logf(z);
            st->ngets++; st->correct += (am == ep->tgt[t]);
        }

        /* 3. KEEP / DELETE each existing chunk (hard decision) */
        float kq[B];
        for (int j = 0; j < B; j++) kq[j] = dotf(P + O_WK + j * D, e, D);
        int m = 0;
        for (int i = 0; i < n; i++) {
            float s = P[O_BK];
            for (int j = 0; j < B; j++) s += pm[i][j] * kq[j];
            if (s > 0) { if (m != i) { mem[m] = mem[i]; memcpy(pm[m], pm[i], sizeof pm[i]); } m++; }
        }
        n = m;

        /* 4. APPEND a new self-written chunk (hard decision, hard bits) */
        if (dotf(P + O_WA, in, D + B) + P[O_BA] > 0 && n < MAXC) {
            chunk_t c = 0;
            for (int j = 0; j < B; j++)
                if (dotf(P + O_WC + j * (D + B), in, D + B) + P[O_BC + j] > 0) c |= (chunk_t)1 << j;
            for (int j = 0; j < B; j++) pm[n][j] = BITPM(c, j);
            mem[n++] = c;
            st->appends++;
            if (x >= K * NV + K) st->noise_appends++;
        }
        if (x >= K * NV + K) st->noise_steps++;
        if (n == MAXC) st->capped++;

        st->memsum += n; if (n > st->memmax) st->memmax = n; st->steps++;
        if (verbose) {
            printf("t=%3d tok=", t);
            if (x < K * NV) printf("SET(%d,%d) ", x / NV, x % NV);
            else if (x < K * NV + K) printf("GET(%d)   ", x - K * NV);
            else printf("noise    ");
            printf(" mem[%d]:", n);
            for (int i = 0; i < n; i++) printf(" %04x", mem[i]);
            printf("\n");
        }
    }
}

/* ---- fitness ---- */
static double LAMBDA = 0.0;  /* cost per chunk held, per step (ramped up during training) */
static double ALPHA  = 0.0;  /* cost per append, per step (ramped together with LAMBDA)   */

/* configuration from the environment, so variants run without recompiling */
static double envd(const char *name, double def) {
    const char *v = getenv(name); return v ? atof(v) : def;
}

static double fitness(const float *P, Episode *eps, int neps) {
    Stats st = {0};
    for (int i = 0; i < neps; i++) run_episode(P, &eps[i], &st, 0);
    double lp = st.ngets ? st.logp / st.ngets : 0;
    return lp - LAMBDA * st.memsum / st.steps - ALPHA * (double)st.appends / st.steps;
}

static Stats last_eval;   /* statistics of the most recent evaluate() call */
static void evaluate(const float *P, const char *name, int mode, int len, int neps, uint64_t seed) {
    Episode ep;
    int cap = len + 3 * K + 8;
    ep.tok = malloc(sizeof(int) * cap); ep.tgt = malloc(sizeof(int) * cap);
    Stats st = {0};
    for (int i = 0; i < neps; i++) {
        gen_episode(&ep, seed + 7919ull * i, len, mode);
        run_episode(P, &ep, &st, 0);
    }
    printf("  %-12s len=%7d  acc=%6.2f%%  mem avg=%5.2f max=%2d  append/noise=%.3f  append/step=%.3f  at-cap=%.3f\n",
           name, len, 100.0 * st.correct / st.ngets,
           st.memsum / st.steps, st.memmax,
           st.noise_steps ? (double)st.noise_appends / st.noise_steps : 0.0,
           (double)st.appends / st.steps, (double)st.capped / st.steps);
    last_eval = st;
    free(ep.tok); free(ep.tgt);
}

/* ---- ES training ---- */
int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);   /* logs survive a killed run */
    int gens   = argc > 1 ? atoi(argv[1]) : 3000;
    int pop    = (int)envd("POP", 256) & ~1;   /* must be even (antithetic pairs) */
    int neps   = (int)envd("NEPS", 24);
    float sigma = (float)envd("SIGMA", 0.08), lr = (float)envd("LR", 0.03);
    int every  = (int)envd("EVERY", 250);      /* generations between progress reports */
    /* penalty schedule: 0 until LSTART*gens, linear ramp to the max at LFULL*gens */
    double lam_max = envd("LAMBDA_MAX", 0.005), alpha_max = envd("ALPHA_MAX", 0.0);
    double lstart = envd("LSTART", 0.5), lfull = envd("LFULL", 0.75);
    int gapmax = (int)envd("GAPMAX", 30);     /* longest noise gap in mode-1 training episodes */
    printf("es: POP=%d NEPS=%d SIGMA=%g LR=%g\n", pop, neps, sigma, lr);
    printf("config: LAMBDA_MAX=%g ALPHA_MAX=%g LSTART=%g LFULL=%g GAPMAX=%d SEED=%g APPEND_BIAS=%s\n",
           lam_max, alpha_max, lstart, lfull, gapmax, envd("SEED", 12345),
           getenv("APPEND_BIAS") ? getenv("APPEND_BIAS") : "random");

    float *P = malloc(sizeof(float) * NP);
    uint64_t s = (uint64_t)envd("SEED", 12345);   /* init, episodes and ES noise */
    for (int i = 0; i < NP; i++) P[i] = 0.3f * nrand(&s);
    P[O_BK] = 1.0f;                   /* start by keeping everything */
    /* APPEND_BIAS: start the append gate open, so training begins from a
       model that writes (unset = random gate, as before) */
    if (getenv("APPEND_BIAS")) P[O_BA] = (float)envd("APPEND_BIAS", 0);

    float *m = calloc(NP, sizeof(float)), *v = calloc(NP, sizeof(float)), *g = malloc(sizeof(float) * NP);
    float *noise = malloc(sizeof(float) * (size_t)(pop / 2) * NP);
    double *fit = malloc(sizeof(double) * pop);
    int *rank = malloc(sizeof(int) * pop);

    Episode *eps = malloc(sizeof(Episode) * neps);
    int epcap = (gapmax > 80 ? gapmax : 80) + 3 * K + 8;
    for (int i = 0; i < neps; i++) { eps[i].tok = malloc(sizeof(int) * epcap); eps[i].tgt = malloc(sizeof(int) * epcap); }

    printf("bitmem: %d params, chunk=%d bits, max %d chunks\n", NP, B, MAXC);
    double t0 = omp_get_wtime();
    for (int gen = 1; gen <= gens; gen++) {
        /* fresh episodes each generation, shared by the whole population */
        for (int i = 0; i < neps; i++) {
            int mode = i % 2;
            int len = mode == 0 ? 20 + splitmix(&s) % 60 : 2 + splitmix(&s) % (gapmax - 1);
            gen_episode(&eps[i], splitmix(&s), len, mode);
        }
        double ramp = ((double)gen / gens - lstart) / (lfull - lstart);
        if (ramp < 0) ramp = 0;
        if (ramp > 1) ramp = 1;
        LAMBDA = lam_max * ramp; ALPHA = alpha_max * ramp;
        uint64_t nseed = splitmix(&s);

        #pragma omp parallel for schedule(dynamic)
        for (int p = 0; p < pop / 2; p++) {
            uint64_t ls = nseed + 0x1234567ull * (p + 1);
            float *eps_p = noise + (size_t)p * NP;
            float *Q = malloc(sizeof(float) * NP);
            for (int i = 0; i < NP; i++) eps_p[i] = nrand(&ls);
            for (int i = 0; i < NP; i++) Q[i] = P[i] + sigma * eps_p[i];
            fit[2 * p] = fitness(Q, eps, neps);
            for (int i = 0; i < NP; i++) Q[i] = P[i] - sigma * eps_p[i];
            fit[2 * p + 1] = fitness(Q, eps, neps);
            free(Q);
        }

        /* centered ranks -> robust to fitness scale */
        for (int i = 0; i < pop; i++) rank[i] = i;
        for (int i = 1; i < pop; i++) {            /* insertion sort, pop is small */
            int r = rank[i], j = i - 1;
            while (j >= 0 && fit[rank[j]] > fit[r]) { rank[j + 1] = rank[j]; j--; }
            rank[j + 1] = r;
        }
        static float w[4096];
        for (int i = 0; i < pop; i++) w[rank[i]] = (float)i / (pop - 1) - 0.5f;

        memset(g, 0, sizeof(float) * NP);
        for (int p = 0; p < pop / 2; p++) {
            float c = w[2 * p] - w[2 * p + 1];
            const float *eps_p = noise + (size_t)p * NP;
            for (int i = 0; i < NP; i++) g[i] += c * eps_p[i];
        }
        /* Adam (ascent) + tiny weight decay */
        const float b1 = 0.9f, b2 = 0.999f;
        float bc1 = 1 - powf(b1, gen), bc2 = 1 - powf(b2, gen);
        for (int i = 0; i < NP; i++) {
            float gi = g[i] / (pop * sigma) - 0.0005f * P[i];
            m[i] = b1 * m[i] + (1 - b1) * gi;
            v[i] = b2 * v[i] + (1 - b2) * gi * gi;
            P[i] += lr * (m[i] / bc1) / (sqrtf(v[i] / bc2) + 1e-8f);
        }

        if (gen % every == 0 || gen == 1) {
            printf("gen %5d  fitness(center)=%.3f  lambda=%.4f alpha=%.4f\n", gen, fitness(P, eps, neps), LAMBDA, ALPHA);
            evaluate(P, "mixed stream", 0, 200, 50, 999);
            evaluate(P, "long gap", 1, 1000, 50, 777);
            fflush(stdout);
        }
    }

    double t1 = omp_get_wtime();
    /* EVAL=quick: short final evaluation; anything else: the full one */
    int quick = getenv("EVAL") && strcmp(getenv("EVAL"), "quick") == 0;
    printf("\n=== final evaluation (unseen lengths, trained on <= 80) ===\n");
    Stats sm, sg;
    if (quick) {
        evaluate(P, "mixed stream", 0, 2000, 20, 4343);  sm = last_eval;
        evaluate(P, "long gap", 1, 1000, 100, 5252);     sg = last_eval;
    } else {
        evaluate(P, "mixed stream", 0, 100, 200, 4242);
        evaluate(P, "mixed stream", 0, 10000, 20, 4343); sm = last_eval;
        evaluate(P, "long gap", 1, 10, 500, 5151);
        evaluate(P, "long gap", 1, 1000, 200, 5252);     sg = last_eval;
        evaluate(P, "long gap", 1, 100000, 20, 5353);
        evaluate(P, "long gap", 1, 1000000, 5, 5454);
    }
    double t2 = omp_get_wtime();
    /* one line per run, for tables: mixed-stream and long-gap results, then times */
    printf("SUMMARY mixed_acc=%.1f mixed_mem=%.2f mixed_max=%d noise_app=%.3f gap_acc=%.1f gap_mem=%.2f gap_max=%d train_s=%.0f eval_s=%.0f\n",
           100.0 * sm.correct / sm.ngets, sm.memsum / sm.steps, sm.memmax,
           sm.noise_steps ? (double)sm.noise_appends / sm.noise_steps : 0.0,
           100.0 * sg.correct / sg.ngets, sg.memsum / sg.steps, sg.memmax, t1 - t0, t2 - t1);

    printf("\n=== trace: memory contents step by step ===\n");
    Episode ep; ep.tok = malloc(sizeof(int) * 64); ep.tgt = malloc(sizeof(int) * 64);
    gen_episode(&ep, 31337, 24, 0);
    Stats st = {0};
    run_episode(P, &ep, &st, 1);

    const char *wpath = getenv("WEIGHTS") ? getenv("WEIGHTS") : "bitmem.weights";
    FILE *f = fopen(wpath, "wb"); fwrite(P, sizeof(float), NP, f); fclose(f);
    return 0;
}
