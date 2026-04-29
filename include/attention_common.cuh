#ifndef ATTENTION_COMMON_CUH
#define ATTENTION_COMMON_CUH

#include <cfloat>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>

constexpr int kThreadsPerBlock = 256;

inline void checkCuda(cudaError_t status, const char* what)
{
    if (status != cudaSuccess)
    {
        throw std::runtime_error(
            std::string(what) + ": " + cudaGetErrorString(status)
        );
    }
}

inline void validateDimensions(int n, int m, int k)
{
    if (n <= 0 || m <= 0 || k <= 0)
    {
        throw std::invalid_argument("attention dimensions must be positive");
    }
}

/**
 * Matrix multiply kernel
 * 
 * Takes in matrices A, B and stores dot product in C.
 */
static __global__ void matMulKernel(
    const float* A,
    const float* B,
    float* C,
    int rowsA,
    int colsA,
    int colsB
)
{
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= rowsA || col >= colsB)
    {
        return;
    }

    float sum = 0.0f;
    for (int i = 0; i < colsA; ++i)
    {
        sum += A[row * colsA + i] * B[i * colsB + col];
    }
    C[row * colsB + col] = sum;
}

/**
 * Computes q, k, v projections from the input and Q, K, V matrices.
 */
inline void projectInput(
    const float* input,
    const float* Q,
    const float* K,
    const float* V,
    float* projectedQ,
    float* projectedK,
    float* projectedV,
    int n,
    int m,
    int k
)
{
    const dim3 block(16, 16);
    const dim3 grid((k + block.x - 1) / block.x, (n + block.y - 1) / block.y);

    matMulKernel<<<grid, block>>>(input, Q, projectedQ, n, m, k);
    matMulKernel<<<grid, block>>>(input, K, projectedK, n, m, k);
    matMulKernel<<<grid, block>>>(input, V, projectedV, n, m, k);
}

#endif
