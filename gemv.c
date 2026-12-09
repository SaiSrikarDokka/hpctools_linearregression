/* -------------------------------------------------------------------------
 * TODO (STUDENT): compute_Xty
 *
 * Compute Xty = X^T * y, where:
 *   X   is N x p (row-major)
 *   y   is N     (vector)
 *   Xty is p     (output, caller-allocated)
 *
 *   Xty[a] = sum over i=0..N-1 of X[i][a] * y[i]
 * ---------------------------------------------------------------------- */
#include "gemv.h"
#include <stddef.h>
#include <string.h>

 // void compute_Xty(const double X[], const double y[], double Xty[],
//                  int N, int p) {

//       for (int a = 0; a < p; a++) {

//         Xty[a] = 0.0;

//         for (int i = 0; i < N; i++) {
//             Xty[a] += X[i * p + a] * y[i];
//         }
//     }

// }


//  Reorder loops to i-a-b and hoist row pointers (Xi, XtXa) for contiguous
//  unit-stride memory access, eliminating cache thrashing and enabling AVX2 SIMD.
//  Accumulate only the upper triangle (b >= a) because X^T X is symmetric,
//  cutting floating-point operations and memory writes nearly in half.


void compute_Xty(const double X[], const double y[], double Xty[],int N, int p) {
    
    memset(Xty, 0, (size_t)p * sizeof(double));

    for (int i = 0; i < N; i++) {
        const double *restrict Xi = &X[(size_t)i * p];
        double yi = y[i];
        for (int a = 0; a < p; a++) {
            Xty[a] += Xi[a] * yi;
        }
    }
}
