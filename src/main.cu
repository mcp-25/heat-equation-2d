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

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

#include "heat.h"

static const char FIELD_MAGIC[8] = {'H', 'E', 'A', 'T', '2', 'D', '0', '1'};

static void generate_default_field(field *temperature, int nx, int ny) {
    temperature->nx = nx;
    temperature->ny = ny;
    temperature->dx = DX;
    temperature->dy = DY;

    size_t total = static_cast<size_t>(nx + 2) * static_cast<size_t>(ny + 2);
    temperature->data = static_cast<double *>(std::malloc(total * sizeof(double)));
    if (!temperature->data) {
        std::fprintf(stderr, "Error allocating temperature field\n");
        std::exit(EXIT_FAILURE);
    }

    /* Initial pattern: cold disc of radius nx / 6 in the center */
    double radius = nx / 6.0;
    for (int i = 0; i < nx + 2; i++) {
        for (int j = 0; j < ny + 2; j++) {
            size_t ind = static_cast<size_t>(i) * (ny + 2) + j;
            int dx = i - nx / 2 + 1;
            int dy = j - ny / 2 + 1;
            if (dx * dx + dy * dy < radius * radius) {
                temperature->data[ind] = 5.0;
            } else {
                temperature->data[ind] = 65.0;
            }
        }
    }

    /* Fixed boundary conditions */
    for (int i = 0; i < nx + 2; i++) {
        temperature->data[static_cast<size_t>(i) * (ny + 2)] = 20.0;
        temperature->data[static_cast<size_t>(i) * (ny + 2) + (ny + 1)] = 70.0;
    }
    for (int j = 0; j < ny + 2; j++) {
        temperature->data[j] = 85.0;
        temperature->data[static_cast<size_t>(nx + 1) * (ny + 2) + j] = 5.0;
    }
}

static int read_field_binary(const char *input_file, field *temperature, int *nsteps_out) {
    FILE *fp = std::fopen(input_file, "rb");
    if (!fp) {
        std::fprintf(stderr, "Error opening input file %s\n", input_file);
        return -1;
    }

    char magic[8];
    int32_t dims[3]; /* nx, ny, nsteps */
    double spacing[2]; /* dx, dy */

    if (std::fread(magic, 1, 8, fp) != 8 || std::memcmp(magic, FIELD_MAGIC, 8) != 0) {
        std::fprintf(stderr, "Invalid input file header in %s\n", input_file);
        std::fclose(fp);
        return -1;
    }
    if (std::fread(dims, sizeof(int32_t), 3, fp) != 3 ||
        std::fread(spacing, sizeof(double), 2, fp) != 2) {
        std::fprintf(stderr, "Error reading metadata from %s\n", input_file);
        std::fclose(fp);
        return -1;
    }

    int nx = dims[0];
    int ny = dims[1];
    int nsteps = dims[2];
    if (nx <= 0 || ny <= 0 || nsteps < 0 || spacing[0] <= 0.0 || spacing[1] <= 0.0) {
        std::fprintf(stderr, "Invalid field metadata in %s\n", input_file);
        std::fclose(fp);
        return -1;
    }

    size_t total = static_cast<size_t>(nx + 2) * static_cast<size_t>(ny + 2);
    double *data = static_cast<double *>(std::malloc(total * sizeof(double)));
    if (!data) {
        std::fprintf(stderr, "Error allocating temperature field (%zu doubles)\n", total);
        std::fclose(fp);
        return -1;
    }

    size_t read_count = std::fread(data, sizeof(double), total, fp);
    std::fclose(fp);
    if (read_count != total) {
        std::fprintf(stderr, "Error reading field data from %s (got %zu of %zu)\n",
                     input_file, read_count, total);
        std::free(data);
        return -1;
    }

    temperature->nx = nx;
    temperature->ny = ny;
    temperature->dx = spacing[0];
    temperature->dy = spacing[1];
    temperature->data = data;
    *nsteps_out = nsteps;
    return 0;
}

static int write_field_binary(const char *output_file, const field *temperature, int nsteps) {
    FILE *fp = std::fopen(output_file, "wb");
    if (!fp) {
        std::fprintf(stderr, "Error opening output file %s\n", output_file);
        return -1;
    }

    int32_t dims[3] = {
        static_cast<int32_t>(temperature->nx),
        static_cast<int32_t>(temperature->ny),
        static_cast<int32_t>(nsteps)
    };
    double spacing[2] = {temperature->dx, temperature->dy};
    size_t total = static_cast<size_t>(temperature->nx + 2) *
                   static_cast<size_t>(temperature->ny + 2);

    bool ok = (std::fwrite(FIELD_MAGIC, 1, 8, fp) == 8) &&
              (std::fwrite(dims, sizeof(int32_t), 3, fp) == 3) &&
              (std::fwrite(spacing, sizeof(double), 2, fp) == 2) &&
              (std::fwrite(temperature->data, sizeof(double), total, fp) == total);
    std::fclose(fp);

    if (!ok) {
        std::fprintf(stderr, "Error writing field to %s\n", output_file);
        return -1;
    }
    return 0;
}

static double average_temperature(const field *temperature) {
    double sum = 0.0;
    int nx = temperature->nx;
    int ny = temperature->ny;
    for (int i = 1; i <= nx; i++) {
        for (int j = 1; j <= ny; j++) {
            sum += temperature->data[static_cast<size_t>(i) * (ny + 2) + j];
        }
    }
    return sum / (static_cast<double>(nx) * static_cast<double>(ny));
}

int main(int argc, char **argv) {
    field temperature = {0, 0, DX, DY, NULL};
    int nsteps = DEFAULT_NSTEPS;
    const char *output_file = NULL;
    bool from_file = false;

    if (argc == 1) {
        generate_default_field(&temperature, DEFAULT_NX, DEFAULT_NY);
    } else if (argc == 2 || argc == 3) {
        /* ./heat_cuda.out <input_file> [output_file] */
        if (read_field_binary(argv[1], &temperature, &nsteps) != 0) {
            return EXIT_FAILURE;
        }
        from_file = true;
        if (argc == 3) {
            output_file = argv[2];
        }
    } else if (argc == 4 || argc == 5) {
        /* ./heat_cuda.out <nx> <ny> <nsteps> [output_file] */
        int nx = std::atoi(argv[1]);
        int ny = std::atoi(argv[2]);
        nsteps = std::atoi(argv[3]);
        if (nx <= 0 || ny <= 0 || nsteps < 0) {
            std::fprintf(stderr, "Invalid parameters: nx and ny must be > 0, nsteps >= 0\n");
            return EXIT_FAILURE;
        }
        generate_default_field(&temperature, nx, ny);
        if (argc == 5) {
            output_file = argv[4];
        }
    } else {
        std::fprintf(stderr,
                     "Usage:\n"
                     "  %s                                     (default 2000x2000, 500 steps)\n"
                     "  %s <input_file> [output_file]          (scenario binary input)\n"
                     "  %s <nx> <ny> <nsteps> [output_file]    (generated disc pattern)\n",
                     argv[0], argv[0], argv[0]);
        return EXIT_FAILURE;
    }

    double a = DIFFUSION_A;
    double dx2 = temperature.dx * temperature.dx;
    double dy2 = temperature.dy * temperature.dy;
    double dt = dx2 * dy2 / (2.0 * a * (dx2 + dy2));

    double start_avg = average_temperature(&temperature);

    int device_count = 0;
    cudaError_t dev_err = cudaGetDeviceCount(&device_count);
    if (dev_err != cudaSuccess || device_count <= 0) {
        std::fprintf(stderr, "No CUDA-capable GPU available: %s\n",
                     cudaGetErrorString(dev_err));
        std::free(temperature.data);
        return EXIT_FAILURE;
    }

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    int ret = heat_eqn_solver_2d(&temperature, a, dt, nsteps);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    cudaError_t last_err = cudaGetLastError();
    if (last_err != cudaSuccess) {
        std::fprintf(stderr, "CUDA unchecked error: %s\n",
                     cudaGetErrorString(last_err));
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        std::free(temperature.data);
        return EXIT_FAILURE;
    }

    if (ret != 0) {
        std::fprintf(stderr, "Solver returned error code %d\n", ret);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        std::free(temperature.data);
        return EXIT_FAILURE;
    }

    float elapsed_ms = 0.0f;
    cudaEventElapsedTime(&elapsed_ms, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    double final_avg = average_temperature(&temperature);

    if (output_file != NULL) {
        if (write_field_binary(output_file, &temperature, nsteps) != 0) {
            std::free(temperature.data);
            return EXIT_FAILURE;
        }
    }

    std::printf("Grid: %d x %d, Steps: %d\n", temperature.nx, temperature.ny, nsteps);
    std::printf("Average temperature at start: %.6f\n", start_avg);
    std::printf("Average temperature at end: %.6f\n", final_avg);
    if (!from_file && temperature.nx == DEFAULT_NX &&
        temperature.ny == DEFAULT_NY && nsteps == DEFAULT_NSTEPS) {
        std::printf("Reference value with default arguments: 59.281239\n");
    }
    std::printf("Execution completed successfully in %f milliseconds.\n", elapsed_ms);

    std::free(temperature.data);
    return EXIT_SUCCESS;
}
