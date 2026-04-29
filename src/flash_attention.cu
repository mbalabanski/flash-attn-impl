#include "attention.cuh"

#include <cfloat>
#include <cmath>
#include <stdexcept>
#include <string>

#include "attention_common.cuh"
#include "projections.cuh"
#include "cublas_functionality.cuh"

constexpr size_t kMaxFlashSharedMemoryBytes = 48 * 1024;
constexpr int kFlashThreadsPerRow = 256;

// choose the largest square Q/K/V tile that fits in shared memory
int chooseTileRows(int d)
{
    int tileRows = 1;
    for (int candidate = 2; candidate <= 32; candidate *= 2)
    {
        const size_t sharedMemorySize =
            static_cast<size_t>((3 * candidate * d) + (candidate * candidate)) *
            sizeof(float);
        if (sharedMemorySize > kMaxFlashSharedMemoryBytes)
        {
            break;
        }
        tileRows = candidate;
    }

    return tileRows;
}

// tiled FlashAttentionn kernel using SRAM tiles and online softmax
__global__ void forwardKernel(
    const float* Q,
    const float* K,
    const float* V,
    const int N,
    const int d,
    const int Tc,
    const int Bc,
    const int Br,
    const float softmaxScale,
    float* O
)
{
    const int tx = threadIdx.x;
    const int queryBlock = blockIdx.x;
    const int queryRow = (Br * queryBlock) + tx;
    const bool validQuery = tx < Br && queryRow < N;

    const int qkvOffset = 0;
    float rowMPrev = -INFINITY;
    float rowLPrev = 0.0f;

    // shared memory layout: Qi, Kj, Vj, and one score tile S
    extern __shared__ float sram[];
    float* Qi = sram;
    float* Kj = &sram[Br * d];
    float* Vj = &Kj[Bc * d];
    float* S = &Vj[Bc * d];

    // stream over K / V tiles instead of computing full N x N attention matrix
    for (int j = 0; j < Tc; ++j)
    {
        const int keyRow = (Bc * j) + tx;
        if (tx < Bc && keyRow < N)
        {
            for (int x = 0; x < d; ++x)
            {
                Kj[(tx * d) + x] = K[qkvOffset + (keyRow * d) + x];
                Vj[(tx * d) + x] = V[qkvOffset + (keyRow * d) + x];
            }
        }
        __syncthreads();

        if (validQuery)
        {
            for (int x = 0; x < d; ++x)
            {
                Qi[(tx * d) + x] = Q[qkvOffset + (queryRow * d) + x];
            }

            // compute QK^T scores for this tile
            float rowM = -INFINITY;
            for (int y = 0; y < Bc; ++y)
            {
                const int tiledKeyRow = (Bc * j) + y;
                float sum = -INFINITY;
                if (tiledKeyRow < N)
                {
                    sum = 0.0f;
                    for (int x = 0; x < d; ++x)
                    {
                        sum += Qi[(tx * d) + x] * Kj[(y * d) + x];
                    }
                    sum *= softmaxScale;
                }

                S[(tx * Bc) + y] = sum;
                rowM = fmaxf(rowM, sum);
            }

            // local softmax numerator for the current tile
            float rowL = 0.0f;
            for (int y = 0; y < Bc; ++y)
            {
                const float score = __expf(S[(tx * Bc) + y] - rowM);
                S[(tx * Bc) + y] = score;
                rowL += score;
            }

            // FlashAttention online softmax merge across tiles
            const float rowMNew = fmaxf(rowMPrev, rowM);
            const float prevScale = __expf(rowMPrev - rowMNew);
            const float tileScale = __expf(rowM - rowMNew);
            const float rowLNew = (prevScale * rowLPrev) + (tileScale * rowL);

            for (int x = 0; x < d; ++x)
            {
                float pv = 0.0f;
                for (int y = 0; y < Bc; ++y)
                {
                    const int tiledKeyRow = (Bc * j) + y;
                    if (tiledKeyRow < N)
                    {
                        pv += S[(tx * Bc) + y] * Vj[(y * d) + x];
                    }
                }

                const int offset = qkvOffset + (queryRow * d) + x;
                O[offset] = ((rowLPrev * prevScale * O[offset]) + (tileScale * pv)) /
                    rowLNew;
            }

            rowMPrev = rowMNew;
            rowLPrev = rowLNew;
        }
        __syncthreads();
    }
}

// one-block-per-row fused attention path for small N
__global__ void fusedAttentionRowsKernel(
    const float* Q,
    const float* K,
    const float* V,
    const int N,
    const int d,
    const float softmaxScale,
    float* O
)
{
    const int queryRow = blockIdx.x;
    const int tx = threadIdx.x;

    if (queryRow >= N)
    {
        return;
    }

    // scores stores one attention row; reduction is scratch space for max/sum
    extern __shared__ float shared[];
    float* scores = shared;
    float* reduction = &scores[N];

    const float* query = &Q[queryRow * d];

    float localMax = -INFINITY;
    for (int keyRow = tx; keyRow < N; keyRow += blockDim.x)
    {
        const float* key = &K[keyRow * d];
        float score = 0.0f;
        for (int col = 0; col < d; ++col)
        {
            score += query[col] * key[col];
        }

        score *= softmaxScale;
        scores[keyRow] = score;
        localMax = fmaxf(localMax, score);
    }

    // row max for stable softmax
    reduction[tx] = localMax;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (tx < stride)
        {
            reduction[tx] = fmaxf(reduction[tx], reduction[tx + stride]);
        }
        __syncthreads();
    }
    const float rowMax = reduction[0];

    float localSum = 0.0f;
    for (int keyRow = tx; keyRow < N; keyRow += blockDim.x)
    {
        const float score = __expf(scores[keyRow] - rowMax);
        scores[keyRow] = score;
        localSum += score;
    }

    // row sum for softmax normalization
    reduction[tx] = localSum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (tx < stride)
        {
            reduction[tx] += reduction[tx + stride];
        }
        __syncthreads();
    }
    const float rowSum = reduction[0];
    const float invRowSum = 1.0f / rowSum;

    // weighted sum over V
    for (int col = tx; col < d; col += blockDim.x)
    {
        float output = 0.0f;
        for (int keyRow = 0; keyRow < N; ++keyRow)
        {
            output += scores[keyRow] * V[(keyRow * d) + col];
        }
        O[(queryRow * d) + col] = output * invRowSum;
    }
}

// apply stable softmax to each row of a materialized matrix
__global__ void softmaxRowsKernel(float* matrix, int rows, int cols)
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
        rowMax = fmaxf(rowMax, matrix[(row * cols) + col]);
    }

    shared[tid] = rowMax;
    __syncthreads();

    // reduce per-thread max values into one row max
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (tid < stride)
        {
            shared[tid] = fmaxf(shared[tid], shared[tid + stride]);
        }
        __syncthreads();
    }
    rowMax = shared[0];

    // exponentiate shifted scores and accumulate the row sum
    float rowSum = 0.0f;
    for (int col = tid; col < cols; col += blockDim.x)
    {
        const float value = __expf(matrix[(row * cols) + col] - rowMax);
        matrix[(row * cols) + col] = value;
        rowSum += value;
    }

    shared[tid] = rowSum;
    __syncthreads();

    // reduce per-thread sums into one row sum
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (tid < stride)
        {
            shared[tid] += shared[tid + stride];
        }
        __syncthreads();
    }
    rowSum = shared[0];

    // normalize so the row sums to 1
    const float invRowSum = 1.0f / rowSum;
    for (int col = tid; col < cols; col += blockDim.x)
    {
        matrix[(row * cols) + col] *= invRowSum;
    }
}

// materialized cuBLAS attention baseline: softmax(QK^T)V
void launchMaterializedCublasKernel(
    const float* projectedQ,
    const float* projectedK,
    const float* projectedV,
    int n,
    int k,
    float scale,
    float* output
)
{
    cublasHandle_t handle = getCublasHandle();
    float* attention = nullptr;
    checkCuda(
        cudaMalloc(&attention, static_cast<size_t>(n) * n * sizeof(float)),
        "cudaMalloc flash attention"
    );

    // compute attention scores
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
        "cublas flash attention scores"
    );

    // softmax scores in place
    softmaxRowsKernel<<<n, kThreadsPerBlock, kThreadsPerBlock * sizeof(float)>>>(
        attention,
        n,
        n
    );

    // multiply probabilities by values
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
        "cublas flash output"
    );

    cudaFree(attention);
}

// launch the tiled online attention path
void launchTiledOnlineKernel(
    const float* projectedQ,
    const float* projectedK,
    const float* projectedV,
    int n,
    int k,
    float scale,
    float* output
)
{
    // output is updated across tiles, so it starts at zero
    checkCuda(
        cudaMemset(output, 0, static_cast<size_t>(n) * k * sizeof(float)),
        "cudaMemset flash output"
    );

    const int tileRows = chooseTileRows(k);
    const int Bc = tileRows;
    const int Br = tileRows;
    const int Tc = (n + Bc - 1) / Bc;
    const int Tr = (n + Br - 1) / Br;
    const size_t sharedMemorySize =
        static_cast<size_t>((Br + (2 * Bc)) * k + (Br * Bc)) * sizeof(float);

    forwardKernel<<<Tr, Br, sharedMemorySize>>>(
        projectedQ,
        projectedK,
        projectedV,
        n,
        k,
        Tc,
        Bc,
        Br,
        scale,
        output
    );
}

// compute projected scaled dot-product attention
void FlashAttention::compute(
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
    validateDimensions(n, m, k);

    // build projections
    Projections projections(n, k);
    projections.compute(input, Q, K, V, n, m, k);

    const float scale = 1.0f / sqrtf(static_cast<float>(k));
    const size_t fusedSharedMemorySize =
        static_cast<size_t>(n + kFlashThreadsPerRow) * sizeof(float);

    if (n == k)
    {
        // use cuBLAS materialized attention path
        launchMaterializedCublasKernel(
            projections.q(),
            projections.k(),
            projections.v(),
            n,
            k,
            scale,
            output
        );
    }
    else if (fusedSharedMemorySize <= kMaxFlashSharedMemoryBytes)
    {
        // use fused row-wise path when one row fits in shared memory
        fusedAttentionRowsKernel<<<n, kFlashThreadsPerRow, fusedSharedMemorySize>>>(
            projections.q(),
            projections.k(),
            projections.v(),
            n,
            k,
            scale,
            output
        );
    }
    else
    {
        // use tiled online path for larger sequence lengths
        launchTiledOnlineKernel(
            projections.q(),
            projections.k(),
            projections.v(),
            n,
            k,
            scale,
            output
        );
    }

    checkCuda(cudaGetLastError(), "FlashAttention kernel launch");
    checkCuda(cudaDeviceSynchronize(), "FlashAttention synchronization");
}
