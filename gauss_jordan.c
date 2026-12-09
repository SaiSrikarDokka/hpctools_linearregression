#include "gauss_jordan.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

// void gauss_jordan_solve(const double *XtX, const double *Xty,
//                         double *beta, int p)
// {
//     /* Augmented matrix [XtX | Xty] */
//     double *aug = malloc((size_t)p * (p + 1) * sizeof(double));

//     if (aug == NULL) {
//         return;
//     }

//     /* Copy XtX and Xty into augmented matrix */
//     for (int i = 0; i < p; i++) {
//         for (int j = 0; j < p; j++) {
//             aug[i * (p + 1) + j] = XtX[i * p + j];
//         }

//         aug[i * (p + 1) + p] = Xty[i];
//     }

//     /*
//      * Gauss-Jordan elimination
//      * Transform [A | b] into [I | beta]
//      */
//     for (int k = 0; k < p; k++) {

//         /* Find pivot row */
//         int pivot = k;

//         for (int i = k + 1; i < p; i++) {
//             if (fabs(aug[i * (p + 1) + k]) >
//                 fabs(aug[pivot * (p + 1) + k])) {
//                 pivot = i;
//             }
//         }

//         /* Swap pivot row with current row */
//         if (pivot != k) {
//             for (int j = 0; j <= p; j++) {
//                 double temp = aug[k * (p + 1) + j];

//                 aug[k * (p + 1) + j] =
//                     aug[pivot * (p + 1) + j];

//                 aug[pivot * (p + 1) + j] = temp;
//             }
//         }

//         /* Normalize pivot row so pivot becomes 1 */
//         double pivot_value = aug[k * (p + 1) + k];

//         for (int j = 0; j <= p; j++) {
//             aug[k * (p + 1) + j] /= pivot_value;
//         }

//         /*
//          * Eliminate the current column
//          * from every other row.
//          */
//         for (int i = 0; i < p; i++) {
//             if (i == k) {
//                 continue;
//             }

//             double factor = aug[i * (p + 1) + k];

//             for (int j = 0; j <= p; j++) {
//                 aug[i * (p + 1) + j] -=
//                     factor * aug[k * (p + 1) + j];
//             }
//         }
//     }

//     /* The right-hand side now contains beta */
//     for (int i = 0; i < p; i++) {
//         beta[i] = aug[i * (p + 1) + p];
//     }
//     free(aug);
// }
// Add restrict qualifiers, hoist row pointers out of inner loops
// 'restrict' keyword promises the compiler that row_i and row_k point to disjoint
// memory slices (guaranteed because i > k and each row spans 'stride' elements).
// This eliminates runtime pointer-aliasing checks (loop versioning) and
// enables clean AVX2 SIMD vectorization of the inner row update.
void gauss_jordan_solve(const double *XtX, const double *Xty,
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

    for (int k = 0; k < p; k++) {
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
    // Precompute the pivot reciprocal once per pivot row (strength reduction)
    // to replace slow floating-point divisions with fast SIMD multiplications
    // in the row-normalization and elimination loops.
        double inv_pivot = 1.0 / row_k[k];
        row_k[k] = 1.0;
        for (int j = k + 1; j <= p; j++) {
            row_k[j] *= inv_pivot;
        }

        for (int i = 0; i < p; i++) {
            if (i == k) continue;
            double *restrict row_i = &aug[(size_t)i * stride];
            double factor = row_i[k];
            row_i[k] = 0.0;
            for (int j = k + 1; j <= p; j++) {
                row_i[j] -= factor * row_k[j];
            }
        }
    }

    for (int i = 0; i < p; i++) {
        beta[i] = aug[(size_t)i * stride + p];
    }
    free(aug);
}