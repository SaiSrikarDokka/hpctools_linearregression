#include "gemm.h"
#include <stddef.h>
#include <string.h>

/* -------------------------------------------------------------------------
 * TODO (STUDENT): compute_XtX
 *
 * Compute XtX = X^T * X, where:
 *   X   is N x p (row-major): X[i*p + j] is element (i,j)
 *   XtX is p x p (row-major, caller-allocated): XtX[a*p + b] is element (a,b)
 *
 *   XtX[a][b] = sum over i=0..N-1 of X[i][a] * X[i][b]
 *
 * Naive triple-nested loop. No blocking, no manual vectorization.
 * ---------------------------------------------------------------------- */
// void compute_XtX(const double X[], double XtX[], int N, int p) {

//   for (int a = 0; a < p; a++) {

//         for (int b = 0; b < p; b++) {

//             XtX[a * p + b] = 0.0;

//             for (int i = 0; i < N; i++) {
//                 XtX[a * p + b] +=
//                     X[i * p + a] * X[i * p + b];
//             }
//         }
//     }

// }

void compute_XtX(const double X[], double XtX[], int N, int p) {
    memset(XtX, 0, (size_t)p * (size_t)p * sizeof(double));

    for (int i = 0; i < N; i++) {
        const double *restrict Xi = &X[(size_t)i * p];
        for (int a = 0; a < p; a++) {
            double xia = Xi[a];
            double *restrict XtXa = &XtX[(size_t)a * p];
            for (int b = 0; b < p; b++) {
                XtXa[b] += xia * Xi[b];
            }
        }
    }
}
