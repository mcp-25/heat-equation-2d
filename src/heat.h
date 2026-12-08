/**
 * **************************************************************
 * WARNING: THIS FILE IS NOT MODIFIABLE UNDER ANY CIRCUMSTANCES.
 * **************************************************************
 *
 * Any modifications to this file will result in the
 * INVALIDATION of your submission. During testing, we will verify
 * that this file has not been altered in any way.
 *
 * Please adhere strictly to the original structure and code in
 * this file. Any changes made to this file will be detected, and
 * the run will be considered invalid.
 *
 * **************************************************************
 */

#ifndef HEAT_H
#define HEAT_H

#include <stddef.h>

/* Fixed grid spacing */
#define DX 0.01
#define DY 0.01

/* Default simulation parameters */
#define DEFAULT_NX     2000
#define DEFAULT_NY     2000
#define DEFAULT_NSTEPS 500
#define DIFFUSION_A    0.5

/* Datatype for 2D temperature field */
typedef struct {
    /* nx and ny are the interior dimensions of the field.
     * The array `data` includes a 1-cell fixed boundary layer on all four sides,
     * so its dimensions are (nx + 2) x (ny + 2) in row-major order:
     *   index(i, j) = i * (ny + 2) + j
     * Interior points are 1 <= i <= nx and 1 <= j <= ny. */
    int nx;
    int ny;
    double dx;
    double dy;
    double *data;
} field;

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Solve the 2D heat equation using an explicit five-point stencil.
 *
 * Evolves `temperature->data` for `nsteps` time steps with diffusion constant
 * `a` and time step `dt`. Boundary cells (i == 0, i == nx + 1, j == 0,
 * j == ny + 1) are fixed and must not be modified.
 *
 * On return, `temperature->data` must contain the final temperature field
 * after `nsteps` iterations.
 *
 * @param temperature Pointer to the temperature field (input and output).
 * @param a           Diffusion constant.
 * @param dt          Time step size.
 * @param nsteps      Number of time steps to simulate.
 *
 * @return 0 on success, non-zero on error.
 */
int heat_eqn_solver_2d(field *temperature, double a, double dt, int nsteps);

#ifdef __cplusplus
}
#endif

#endif /* HEAT_H */
