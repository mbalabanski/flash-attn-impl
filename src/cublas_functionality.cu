#include "cublas_functionality.cuh"

cublasHandle_t getCublasHandle()
{
    static CublasContext context;
    return context.handle;
}

void cublasGemm(
    cublasHandle_t handle,
    cublasOperation_t opA,
    cublasOperation_t opB,
    int rowsC,
    int colsC,
    int inner,
    const float* A,
    int lda,
    const float* B,
    int ldb,
    float* C,
    int ldc,
    float alphaValue,
    float betaValue,
    const char* label
)
{
    checkCublas(
        cublasGemmEx(
            handle,
            opA,
            opB,
            rowsC,
            colsC,
            inner,
            &alphaValue,
            A,
            CUDA_R_32F,
            lda,
            B,
            CUDA_R_32F,
            ldb,
            &betaValue,
            C,
            CUDA_R_32F,
            ldc,
            CUBLAS_COMPUTE_32F_FAST_TF32,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        ),
        label
    );
}



void matrix_multiply(
    cublasHandle_t handle,
    cublasOperation_t opA,
    cublasOperation_t opB,
    int rowsC,
    int colsC,
    int inner,
    const float* A,
    int lda,
    const float* B,
    int ldb,
    float* C,
    int ldc,
    const char* label
)
{
    // cublasGemm computes C = alpha * A * B + beta * C
    // for this use case, we only want C = A * B so we can set beta = 0 and alpha = 1

    cublasGemm(
        handle, opA, opB, rowsC, 
        colsC, inner, A, lda, B,
        ldb, C, ldc, 1.0, 0.0, label
    );
}
