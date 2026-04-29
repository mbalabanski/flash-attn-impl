#ifndef ATTENTION_CUH
#define ATTENTION_CUH

/**
 * Interface for implementing Scaled Dot Product Attention.
 * 
 * A transformer's attention mechanism is defined by the formula:
 * softmax(Q @ K.T / sqrt(d)) @ V.
 * With @ being defined as matrix multiplication.
 */
class IAttentionImplementation
{
public:
    virtual ~IAttentionImplementation() = default;

    /**
     * Computes scaled dot product attention from an input sequence and
     * projection matrices.
     * 
     * @param input the input sequence matrix (n, m)
     * @param Q the query projection matrix (m, k)
     * @param K the key projection matrix (m, k)
     * @param V the value projection matrix (m, k)
     * @param n sequence length
     * @param m input embedding dimension
     * @param k query/key/value embedding dimension
     * @param output the output matrix (n, k)
     */
    virtual void compute(
        float* input,
        float* Q, 
        float* K, 
        float* V, 
        int n, int m, int k,
        float* output
    ) = 0;
};

/**
 * Computes attention with a straightforward kernel-based implementation of
 * the Scaled Dot Product Attention formula.
 */
class NaiveAttention : public IAttentionImplementation
{
public:
    void compute(
        float* input,
        float* Q,
        float* K,
        float* V,
        int n, int m, int k,
        float* output
    ) override;
};

/**
 * Computes attention with the same materialized algorithm as NaiveAttention,
 * but uses cuBLAS for the score and output matrix multiplies.
 */
class NaiveCublasAttention : public IAttentionImplementation
{
public:
    void compute(
        float* input,
        float* Q,
        float* K,
        float* V,
        int n, int m, int k,
        float* output
    ) override;
};

class FlashAttention : public IAttentionImplementation
{
public:
    void compute(
        float* input,
        float* Q,
        float* K,
        float* V,
        int n, int m, int k,
        float* output
    ) override;
};

#endif
