// Each block reads a padded row of both inputs. Every value participates
// in the finite check, even when the CPU would never use it for Ward.
extern "C" __global__ void pack_pool_inputs(
    const float *__restrict__ vectors, const float *__restrict__ dots,
    const unsigned *__restrict__ plan, float *__restrict__ output,
    unsigned width, unsigned dim, unsigned count) {
    const unsigned row = blockIdx.x;
    const unsigned doc = blockIdx.y;
    const unsigned src = doc * width + row;
    const unsigned n = plan[2 * doc];
    const unsigned start = plan[2 * doc + 1];
    bool bad = false;

    for (unsigned j = threadIdx.x; j < dim; j += blockDim.x) {
        float v = vectors[src * dim + j];
        bad |= (__float_as_uint(v) & 0x7fffffffu) >= 0x7f800000u;
        if (row < n) {
            output[start + row * dim + j] = v;
        }
    }
    for (unsigned j = threadIdx.x; j < width; j += blockDim.x) {
        float v = dots[src * width + j];
        bad |= (__float_as_uint(v) & 0x7fffffffu) >= 0x7f800000u;
        if (row < j && j < n) {
            // Preceding rows have n-1, n-2, ... entries. The host
            // limits n to 65535 so the product fits before halving.
            unsigned before = row * (2 * n - row - 1) / 2;
            output[start + n * dim + before + (j - row - 1)] = v;
        }
    }
    if (bad) {
        atomicExch(output + count, 1.0f);
    }
}
