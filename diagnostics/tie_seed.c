// WorkBuddy 2026-12-22. Tie-breaking seed sensitivity kernel (window7_v1).
// Arm codes: 0 RND, 1 NBR_shared, 2 NBR_independent, 3 VPD.
// The ordering of wet-template members (T > 0) uses the fixed formal stream U0.
// Dry-template members (T == 0) are ordered per arm:
//   0: 1e-9*U
//   1: S + 1e-9*U                                  (formal NBR)
//   2: 1e-9*W if S == 0 else S + 1e-9*U            (independent random numbers inside S == 0)
//   3: -V + 1e-9*U                                 (formal VPD)
// Wet-template members always rank above dry-template members, as in shuf.c.
// Only cells with excess zeros (nt > c) depend on the dry-template order; base_prepare
// assigns the wet-template members, and arm_shuffle rewrites the top e dry members.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

static inline uint64_t bit(int j) { return (uint64_t)1 << j; }

// S[m*n+i] = sum of T[m*n+k] over valid land neighbours k (double accumulator, float32 inputs).
API void tie_neighsum(int n, const int *nb, const float *T, double *S)
{
    for (int m = 0; m < 50; m++) {
        const float *Tm = T + (size_t)m * n;
        double *Sm = S + (size_t)m * n;
        for (int i = 0; i < n; i++) {
            const int *b = nb + (size_t)i * 8;
            double q = 0.0;
            for (int v = 0; v < 8; v++) {
                int k = b[v];
                if (k >= 0) q += (double)Tm[k];
            }
            Sm[i] = q;
        }
    }
}

// Base assignment: wet-template members ordered by T + 1e-9*U0; dry members receive zero.
API int tie_base(int n, const float *T, const double *U0, const float *Ys,
                 double *X, uint64_t *wet, uint64_t *dry)
{
    for (int i = 0; i < n; i++) {
        double *Xi = X + (size_t)i * 50;
        for (int j = 0; j < 50; j++) Xi[j] = 0.0;
        uint64_t dm = 0;
        int key_i[50];
        double key[50];
        int nv = 0;
        for (int j = 0; j < 50; j++) {
            float t = T[(size_t)j * n + i];
            if (t == 0.0f) dm |= bit(j);
            else {
                key_i[nv] = j;
                key[nv] = (double)t + 1e-9 * U0[(size_t)j * n + i];
                nv++;
            }
        }
        const float *Yi = Ys + (size_t)i * 50;
        int w = 0;
        for (int r = 0; r < 50; r++) if (Yi[r] > 0.0f) w++;
        int c = 50 - w;
        int nt = 50 - nv;
        // insertion sort of wet-template members by key (stable, index order)
        for (int a = 1; a < nv; a++) {
            int v = key_i[a];
            double kv = key[a];
            int l = a;
            while (l > 0 && key[l - 1] > kv) { key_i[l] = key_i[l - 1]; key[l] = key[l - 1]; l--; }
            key_i[l] = v;
            key[l] = kv;
        }
        uint64_t wm_bits = 0;
        for (int t = 0; t < nv; t++) {
            int j = key_i[t];
            int rank = nt + t;
            if (rank >= c && Yi[rank] > 0.0f) {
                Xi[j] = (double)Yi[rank];
                wm_bits |= bit(j);
            }
        }
        dry[i] = dm;
        wet[i] = wm_bits;
    }
    return 0;
}

// Copy the base assignment and re-order the top e dry-template members in affected cells.
API int tie_arm(int n, const float *T, const float *V, const double *S,
                const double *U, const double *W, const float *Ys,
                const unsigned char *nt_arr, const unsigned char *c_arr, const unsigned char *e_arr,
                const double *baseX, const uint64_t *baseWet, const uint64_t *baseDry,
                int arm, double *X, uint64_t *wet, uint64_t *dry)
{
    memcpy(X, baseX, (size_t)n * 50 * sizeof(double));
    memcpy(wet, baseWet, (size_t)n * sizeof(uint64_t));
    memcpy(dry, baseDry, (size_t)n * sizeof(uint64_t));
    for (int i = 0; i < n; i++) {
        int e = (int)e_arr[i];
        if (e <= 0) continue;
        int nt = (int)nt_arr[i];
        int c = (int)c_arr[i];
        int dix[50];
        double dkey[50], dtie[50];
        int nd = 0;
        for (int j = 0; j < 50; j++) {
            float t = T[(size_t)j * n + i];
            if (t != 0.0f) continue;
            double s = S[(size_t)j * n + i];
            double k, tb;
            if (arm == 0) {
                k = 1e-9 * U[(size_t)j * n + i];
                tb = U[(size_t)j * n + i];
            } else if (arm == 1) {
                k = s + 1e-9 * U[(size_t)j * n + i];
                tb = U[(size_t)j * n + i];
            } else if (arm == 2) {
                if (s == 0.0) {
                    k = 1e-9 * W[(size_t)j * n + i];
                    tb = W[(size_t)j * n + i];
                } else {
                    k = s + 1e-9 * U[(size_t)j * n + i];
                    tb = U[(size_t)j * n + i];
                }
            } else {
                k = -(double)V[(size_t)j * n + i] + 1e-9 * U[(size_t)j * n + i];
                tb = U[(size_t)j * n + i];
            }
            dix[nd] = j;
            dkey[nd] = k;
            dtie[nd] = tb;
            nd++;
        }
        if (nd != nt) return -2;
        // insertion sort dry-template members ascending; exact double ties follow
        // the jitter stream ascending, as in the formal shuf.c two-stage stable sort.
        for (int a = 1; a < nd; a++) {
            int v = dix[a];
            double kv = dkey[a], tb = dtie[a];
            int l = a;
            while (l > 0 && (dkey[l - 1] > kv ||
                             (dkey[l - 1] == kv && dtie[l - 1] > tb))) {
                dix[l] = dix[l - 1];
                dkey[l] = dkey[l - 1];
                dtie[l] = dtie[l - 1];
                l--;
            }
            dix[l] = v;
            dkey[l] = kv;
            dtie[l] = tb;
        }
        int start = nt - e;  // equals c
        if (start != c) return -3;
        if (start < 0 || nt > 50) return -4;
        const float *Yi = Ys + (size_t)i * 50;
        uint64_t wb = wet[i];
        for (int l = 0; l < e; l++) {
            int j = dix[start + l];
            int rank = start + l;
            double val = (double)Yi[rank];
            if (!(val > 0.0)) return -5;
            X[(size_t)i * 50 + j] = val;
            wb |= bit(j);
        }
        wet[i] = wb;
    }
    return 0;
}

API void tie_iso(int N, const int *nb, const uint64_t *masks, uint64_t *alone)
{
    for (int i = 0; i < N; i++) {
        uint64_t v = masks[i];
        if (!v) { alone[i] = 0; continue; }
        const int *b = nb + (size_t)i * 8;
        for (int j = 0; j < 8; j++) {
            int k = b[j];
            if (k >= 0) v &= ~masks[k];
        }
        alone[i] = v;
    }
}

// Same equally weighted adjacent-land-pair VS formula as fixed_window.c / local_vs.py.
API double tie_vs(int np, int *a, int *b, double *x, double *o)
{
    double sum = 0.0;
    for (int i = 0; i < np; i++) {
        double *u = x + 50 * a[i], *v = x + 50 * b[i], s = 0.0;
        for (int j = 0; j < 50; j++) s += sqrt(fabs(u[j] - v[j]));
        double e = s / 50.0 - sqrt(fabs(o[a[i]] - o[b[i]]));
        sum += e * e;
    }
    return sum / np;
}
