#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

#include "heat.h"

/* Implement the CUDA 2D heat equation solver here.
 * You may add includes, CUDA kernels, and helper functions.
 * Keep the explicit five-point finite difference scheme and the public
 * function signature declared in src/heat.h.
 *
 * Boundary cells (i == 0, i == nx + 1, j == 0, j == ny + 1) are fixed and
 * must not be modified. On return, temperature->data must contain the final
 * temperature field after nsteps iterations.
 *
 * The starting implementation below is a working sequential CPU baseline.
 */

int heat_eqn_solver_2d(field *temperature, double a, double dt, int nsteps) {
    if (!temperature || !temperature->data || nsteps < 0) {
        return -1;
    }
    if (nsteps == 0) {
        return 0;
    }

    int nx = temperature->nx;
    int ny = temperature->ny;
    int stride = ny + 2;
    double dx2 = temperature->dx * temperature->dx;
    double dy2 = temperature->dy * temperature->dy;
    size_t total = static_cast<size_t>(nx + 2) * static_cast<size_t>(stride);

    double *aux = static_cast<double *>(std::malloc(total * sizeof(double)));
    if (!aux) {
        std::fprintf(stderr, "Error allocating auxiliary buffer\n");
        return -1;
    }

    /* Copy initial state (including fixed boundary cells) */
    std::memcpy(aux, temperature->data, total * sizeof(double));

    double *prev = temperature->data;
    double *curr = aux;

    for (int iter = 0; iter < nsteps; iter++) {
        for (int i = 1; i <= nx; i++) {
            for (int j = 1; j <= ny; j++) {
                size_t ind = static_cast<size_t>(i) * stride + j;
                size_t ip  = static_cast<size_t>(i + 1) * stride + j;
                size_t im  = static_cast<size_t>(i - 1) * stride + j;
                size_t jp  = ind + 1;
                size_t jm  = ind - 1;

                curr[ind] = prev[ind] + a * dt * (
                    (prev[ip] - 2.0 * prev[ind] + prev[im]) / dx2 +
                    (prev[jp] - 2.0 * prev[ind] + prev[jm]) / dy2
                );
            }
        }
        double *tmp = curr;
        curr = prev;
        prev = tmp;
    }

    /* Ensure the final state is stored in temperature->data */
    if (prev != temperature->data) {
        std::memcpy(temperature->data, prev, total * sizeof(double));
    }

    std::free(aux);
    return 0;
}
