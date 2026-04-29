#ifndef CUBLAS_FUNCTIONALITY_CUH
#define CUBLAS_FUNCTIONALITY_CUH

#include <stdexcept>
#include <string>

#include <cuda_runtime.h>
#include <cublas_v2.h>


inline void checkCublas(cublasStatus_t status, const char* what)
{
    if (status != CUBLAS_STATUS_SUCCESS)
    {
        throw std::runtime_error(
            std::string(what) + ": cuBLAS call failed with status "
            + std::to_string(static_cast<int>(status))
        );
    }
}

struct CublasContext
{
    CublasContext()
    {
        checkCublas(cublasCreate(&handle), "cublasCreate");
        checkCublas(cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH), "cublasSetMathMode");
    }

    ~CublasContext()
    {
        if (handle != nullptr)
        {
            cublasDestroy(handle);
        }
    }

    cublasHandle_t handle = nullptr;
};

cublasHandle_t getCublasHandle();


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
);

/**
 * Matrix multiply using cuBLAS.
 *
 * Computes C = A * B, using opA and opB to optionally transpose the inputs.
 *
 * @param handle the cuBLAS handle
 * @param opA the operation for A (normal, transpose, conjugate transpose)
 * @param opB the operation for B (normal, transpose, conjugate transpose)
 * @param rowsC number of rows in output matrix C
 * @param colsC number of columns in output matrix C
 * @param inner shared inner dimension between A and B
 * @param A pointer to matrix A on the device
 * @param lda leading dimension of A
 * @param B pointer to matrix B on the device
 * @param ldb leading dimension of B
 * @param C pointer to output matrix C on the device
 * @param ldc leading dimension of C
 * @param label short label used for error reporting/debugging
 */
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
);

#endif
