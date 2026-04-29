#ifndef PROJECTIONS_CUH
#define PROJECTIONS_CUH

#include <cstddef>
#include <utility>

#include <cuda_runtime.h>

#include "cublas_functionality.cuh"
#include "attention_common.cuh"



/**
 * RAII wrapper for projections.
 * 
 * Computes query, key, and value projections from an input (q, k, v) and projection matrices (Q, K, V).
 */
class Projections
{
public:
    Projections(int n, int k)
    {
        const size_t bytes = static_cast<size_t>(n) * k * sizeof(float);
    
        checkCuda(cudaMalloc(&q_, bytes), "cudaMalloc projected Q");
        checkCuda(cudaMalloc(&k_, bytes), "cudaMalloc projected K");
        checkCuda(cudaMalloc(&v_, bytes), "cudaMalloc projected V");
    }

    // Rule of 5 methods for cleaning up projection

    ~Projections()
    {
        release();
    }

    Projections(const Projections&) = delete;
    Projections& operator=(const Projections&) = delete;

    Projections(Projections&& other) noexcept
    {
        swap(other);
    }

    Projections& operator=(Projections&& other) noexcept
    {
        if (this != &other)
        {
            release();
            swap(other);
        }
        return *this;
    }

    float* q() const
    {
        return q_;
    }

    float* k() const
    {
        return k_;
    }

    float* v() const
    {
        return v_;
    }

    
    /**
     * Computes the projections for an input x.
     * 
     * The three projections are defined by:
     * q = Q * x
     * k = K * x
     * v = V * x
     */
    void compute(
        const float* input,
        const float* Q,
        const float* K,
        const float* V,
        int n,
        int m,
        int k
    )
    {
        cublasHandle_t handle = getCublasHandle();

        matrix_multiply(
            handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            k,
            n,
            m,
            Q,
            k,
            input,
            m,
            q_,
            k,
            "projected Q"
        );
        matrix_multiply(
            handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            k,
            n,
            m,
            K,
            k,
            input,
            m,
            k_,
            k,
            "projected K"
        );
        matrix_multiply(
            handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            k,
            n,
            m,
            V,
            k,
            input,
            m,
            v_,
            k,
            "projected V"
        );
    }

private:
    void release() noexcept
    {
        cudaFree(q_);
        cudaFree(k_);
        cudaFree(v_);
        q_ = nullptr;
        k_ = nullptr;
        v_ = nullptr;
    }

    void swap(Projections& other) noexcept
    {
        std::swap(q_, other.q_);
        std::swap(k_, other.k_);
        std::swap(v_, other.v_);
    }

    float* q_ = nullptr;
    float* k_ = nullptr;
    float* v_ = nullptr;
};

#endif
