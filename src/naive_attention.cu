#include "attention.cuh"

#include <cfloat>
#include <cmath>

#include "attention_common.cuh"
#include "cublas_functionality.cuh"
#include "projections.cuh"

// compute scaled QK^T attention scores
__global__ void attentionScoresKernel(
    const float* Q,
    const float* K,
    float* scores,
    int n,
    int k,
    float scale
)
{
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= n || col >= n)
    {
        return;
    }

    // dot product between one query row and one key row
    float sum = 0.0f;
    for (int i = 0; i < k; ++i)
    {
        sum += Q[row * k + i] * K[col * k + i];
    }

    scores[row * n + col] = sum * scale;
}

// apply stable row-wise softmax to the attention matrix
__global__ void softmaxRowsKernelNaive(float* matrix, int rows, int cols)
{
    extern __shared__ float shared[];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    if (row >= rows)
    {
        return;
    }

    // find max value in this row for numerical stability
    float rowMax = -FLT_MAX;
    for (int col = tid; col < cols; col += blockDim.x)
    {
        rowMax = fmaxf(rowMax, matrix[row * cols + col]);
    }

    shared[tid] = rowMax;
    __syncthreads();

    // reduce all thread-local max values
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (tid < stride)
        {
            shared[tid] = fmaxf(shared[tid], shared[tid + stride]);
        }
        __syncthreads();
    }
    rowMax = shared[0];

    // exponentiate shifted scores and sum them
    float rowSum = 0.0f;
    for (int col = tid; col < cols; col += blockDim.x)
    {
        const float value = expf(matrix[row * cols + col] - rowMax);
        matrix[row * cols + col] = value;
        rowSum += value;
    }

    shared[tid] = rowSum;
    __syncthreads();

    // reduce all thread-local sums
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (tid < stride)
        {
            shared[tid] += shared[tid + stride];
        }
        __syncthreads();
    }
    rowSum = shared[0];

    // normalize the row
    for (int col = tid; col < cols; col += blockDim.x)
    {
        matrix[row * cols + col] /= rowSum;
    }
}

// compute output = attention * V
__global__ void applyAttentionKernel(
    const float* attention,
    const float* V,
    float* output,
    int n,
    int k
)
{
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= n || col >= k)
    {
        return;
    }

    // dot product between one attention row and one V column
    float sum = 0.0f;
    for (int i = 0; i < n; ++i)
    {
        sum += attention[row * n + i] * V[i * k + col];
    }

    output[row * k + col] = sum;
}

// launch naive CUDA kernel for QK^T scores
void computeAttentionScoresNaive(
    const float* projectedQ,
    const float* projectedK,
    float* attention,
    int n,
    int k
)
{
    const float scale = 1.0f / sqrtf(static_cast<float>(k));

    // one thread computes one score entry
    const dim3 block(16, 16);
    const dim3 scoreGrid((n + block.x - 1) / block.x, (n + block.y - 1) / block.y);

    attentionScoresKernel<<<scoreGrid, block>>>(
        projectedQ,
        projectedK,
        attention,
        n,
        k,
        scale
    );
}

// use cuBLAS to compute QK^T scores
void computeAttentionScoresCublas(
    const float* projectedQ,
    const float* projectedK,
    float* attention,
    int n,
    int k
)
{
    cublasHandle_t handle = getCublasHandle();
    const float scale = 1.0f / sqrtf(static_cast<float>(k));

    // attention = scale * K^T * Q
    cublasGemm(
        handle,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        n,
        n,
        k,
        projectedK,
        k,
        projectedQ,
        k,
        attention,
        n,
        scale,
        0.0f,
        "NaiveCublasAttention scores"
    );
}

// launch naive CUDA kernel for attention * V
void applyAttentionNaive(
    const float* attention,
    const float* projectedV,
    float* output,
    int n,
    int k
)
{
    // one thread computes one output entry
    const dim3 block(16, 16);
    const dim3 outputGrid((k + block.x - 1) / block.x, (n + block.y - 1) / block.y);

    applyAttentionKernel<<<outputGrid, block>>>(
        attention,
        projectedV,
        output,
        n,
        k
    );
}

// use cuBLAS to compute attention * V
void applyAttentionCublas(
    const float* attention,
    const float* projectedV,
    float* output,
    int n,
    int k
)
{
    cublasHandle_t handle = getCublasHandle();

    // output = V * attention
    matrix_multiply(
        handle,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        k,
        n,
        n,
        projectedV,
        k,
        attention,
        n,
        output,
        k,
        "NaiveCublasAttention output"
    );
}

// shared materialized attention path
void runMaterializedAttention(
    float* input,
    float* Q,
    float* K,
    float* V,
    int n,
    int m,
    int k,
    float* output,
    void (*scoreComputer)(const float*, const float*, float*, int, int),
    void (*applyComputer)(const float*, const float*, float*, int, int),
    const char* label
)
{
    float* attention = nullptr;

    validateDimensions(n, m, k);

    // build projections
    Projections projections(n, k);
    checkCuda(
        cudaMalloc(&attention, static_cast<size_t>(n) * n * sizeof(float)),
        "cudaMalloc attention"
    );

    projectInput(input, Q, K, V, projections.q(), projections.k(), projections.v(), n, m, k);

    // compute attention = softmax(QK^T / sqrt(k))
    scoreComputer(projections.q(), projections.k(), attention, n, k);

    softmaxRowsKernelNaive<<<n, kThreadsPerBlock, kThreadsPerBlock * sizeof(float)>>>(
        attention,
        n,
        n
    );

    // apply attention weights to values
    applyComputer(attention, projections.v(), output, n, k);

    checkCuda(cudaGetLastError(), label);
    checkCuda(cudaDeviceSynchronize(), "materialized attention synchronization");

    cudaFree(attention);
}

// naive CUDA implementation of materialized attention
void NaiveAttention::compute(
    float* input,
    float* Q,
    float* K,
    float* V,
    int n,
    int m,
    int k,
    float* output
)
{
    runMaterializedAttention(
        input,
        Q,
        K,
        V,
        n,
        m,
        k,
        output,
        computeAttentionScoresNaive,
        applyAttentionNaive,
        "NaiveAttention launch"
    );
}

// cuBLAS implementation of materialized attention
void NaiveCublasAttention::compute(
    float* input,
    float* Q,
    float* K,
    float* V,
    int n,
    int m,
    int k,
    float* output
)
{
    runMaterializedAttention(
        input,
        Q,
        K,
        V,
        n,
        m,
        k,
        output,
        computeAttentionScoresCublas,
        applyAttentionCublas,
        "NaiveCublasAttention launch"
    );
}