#include "gaussian.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* -------------------------------------------------------------------------
 * TODO (STUDENT): gaussian_elimination_solve
 *
 * Solve the p x p system:
 *
 *   XtX * beta = Xty
 *
 * using Gaussian elimination with partial pivoting, followed by back
 * substitution:
 *
 *   1. Build an augmented p x (p+1) matrix [XtX | Xty] (work on a local
 *      copy — do not modify XtX/Xty in place, you may want to keep them
 *      for the report).
 *   2. Forward elimination: for each pivot column k = 0..p-1,
 *        a. partial pivoting: find the row r >= k with the largest
 *           absolute value in column k, and swap rows k and r if r != k
 *           (this avoids dividing by a very small/zero pivot).
 *        b. eliminate column k from all rows below k by subtracting an
 *           appropriate multiple of row k.
 *   3. Back substitution: once the augmented matrix is in upper
 *      triangular form, solve for beta[p-1], beta[p-2], ..., beta[0]
 *      from the bottom row upward.
 *
 * XtX  : p x p, row-major (read-only)
 * Xty  : p (right-hand side, read-only)
 * beta : p (output, caller-allocated)
 * ---------------------------------------------------------------------- */
// void gaussian_elimination_solve(const double *XtX, const double *Xty,
//                                 double *beta, int p) {
//     double *aug = malloc((size_t)p * (p + 1) * sizeof(double));

//     if (aug == NULL) {
//         return;
//     }

//     /* Copy XtX and Xty into augmented matrix. */
//     for (int i = 0; i < p; i++) {

//         for (int j = 0; j < p; j++) {
//             aug[i * (p + 1) + j] =
//                 XtX[i * p + j];
//         }

//         aug[i * (p + 1) + p] = Xty[i];
//     }

//     /* Forward elimination with partial pivoting. */
//     for (int k = 0; k < p - 1; k++) {

//         /* Find row with largest absolute value in pivot column. */
//         int pivot = k;

//         for (int i = k + 1; i < p; i++) {
//             if (fabs(aug[i * (p + 1) + k]) >
//                 fabs(aug[pivot * (p + 1) + k])) {
//                 pivot = i;
//             }
//         }

//         /* Swap rows if necessary. */
//         if (pivot != k) {
//             for (int j = 0; j <= p; j++) {
//                 double temp = aug[k * (p + 1) + j];

//                 aug[k * (p + 1) + j] =
//                     aug[pivot * (p + 1) + j];

//                 aug[pivot * (p + 1) + j] = temp;
//             }
//         }

//         /* Eliminate entries below the pivot. */
//         for (int i = k + 1; i < p; i++) {

//             double factor =
//                 aug[i * (p + 1) + k] /
//                 aug[k * (p + 1) + k];

//             for (int j = k; j <= p; j++) {
//                 aug[i * (p + 1) + j] -=
//                     factor * aug[k * (p + 1) + j];
//             }
//         }
//     }

//     /* Back substitution. */
//     for (int i = p - 1; i >= 0; i--) {

//         beta[i] = aug[i * (p + 1) + p];

//         for (int j = i + 1; j < p; j++) {
//             beta[i] -=
//                 aug[i * (p + 1) + j] * beta[j];
//         }

//         beta[i] /= aug[i * (p + 1) + i];
//     }

//     /* Free temporary augmented matrix. */
//     free(aug);

// }

// Add restrict qualifiers, hoist row pointers out of inner loops, precompute inv_pivot, accumulate back-substitution in a scalar register, 
// and skip already-zeroed columns (j > k) in Gauss-Jordan.
// 'restrict' keyword promises the compiler that row_i and row_k point to disjoint
// memory slices (guaranteed because i > k and each row spans 'stride' elements).
// This eliminates runtime pointer-aliasing checks (loop versioning) and
// enables clean AVX2 SIMD vectorization of the inner row update.

void gaussian_elimination_solve(const double *XtX, const double *Xty,
                                double *beta, int p) {
    const size_t stride = (size_t)p + 1;
    
    double *restrict aug = malloc((size_t)p * stride * sizeof(double));
    if (aug == NULL) {
        return;
    }

    for (int i = 0; i < p; i++) {
        memcpy(&aug[(size_t)i * stride], &XtX[(size_t)i * p], (size_t)p * sizeof(double));
        aug[(size_t)i * stride + p] = Xty[i];
    }

    for (int k = 0; k < p - 1; k++) {
        int pivot = k;
        double max_val = fabs(aug[(size_t)k * stride + k]);

        for (int i = k + 1; i < p; i++) {
            double val = fabs(aug[(size_t)i * stride + k]);
            if (val > max_val) {
                max_val = val;
                pivot = i;
            }
        }

        double *restrict row_k = &aug[(size_t)k * stride];
        if (pivot != k) {
            double *restrict row_p = &aug[(size_t)pivot * stride];
            for (int j = k; j <= p; j++) {
                double temp = row_k[j];
                row_k[j] = row_p[j];
                row_p[j] = temp;
            }
        }

        double inv_pivot = 1.0 / row_k[k];
        for (int i = k + 1; i < p; i++) {
            double *restrict row_i = &aug[(size_t)i * stride];
            double factor = row_i[k] * inv_pivot;
            row_i[k] = 0.0;

            for (int j = k + 1; j <= p; j++) {
                row_i[j] -= factor * row_k[j];
            }
        }
    }

    for (int i = p - 1; i >= 0; i--) {
        const double *restrict row_i = &aug[(size_t)i * stride];
//   Accumulate the dot product in a local scalar variable held in a
//   CPU register instead of updating beta[i] in memory on every iteration.
//   Eliminates memory-carried dependencies so the compiler can vectorize the
//   inner loop with AVX2 and write beta[i] to memory only once.
         double sum = row_i[p];

        for (int j = i + 1; j < p; j++) {
            sum -= row_i[j] * beta[j];
        }
        beta[i] = sum / row_i[i];
    }

    free(aug);
}
