
#include "attention.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>


constexpr int kBenchmarkTrials = 15;
const std::vector<int> kMatrixSizes = {1024, 2048};

void checkCuda(cudaError_t status, const char* what)
{
    if (status != cudaSuccess)
    {
        throw std::runtime_error(
            std::string(what) + ": " + cudaGetErrorString(status)
        );
    }
}

std::vector<float> makeRandomMatrix(size_t elementCount)
{
    std::vector<float> matrix(elementCount);
    static std::mt19937 generator(4122);
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);

    std::generate(matrix.begin(), matrix.end(), [&]() {
        return distribution(generator);
    });

    return matrix;
}

float* copyToDevice(
    const std::vector<float>& hostMatrix, 
    const char* label
)
{
    float* deviceMatrix = nullptr;
    const size_t bytes = hostMatrix.size() * sizeof(float);
    checkCuda(cudaMalloc(&deviceMatrix, bytes), (std::string("cudaMalloc ") + label).c_str());
    checkCuda(
        cudaMemcpy(deviceMatrix, hostMatrix.data(), bytes, cudaMemcpyHostToDevice),
        (std::string("cudaMemcpy ") + label).c_str()
    );
    return deviceMatrix;
}

double averageRuntimeMs(const std::vector<double>& runtimes)
{
    return std::reduce(runtimes.begin(), runtimes.end(), 0.0) /
        static_cast<double>(runtimes.size());
}

std::vector<double> benchmarkImplementation(
    IAttentionImplementation& implementation,
    float* input,
    float* Q,
    float* K,
    float* V,
    int size
)
{
    std::vector<double> runtimes;
    runtimes.reserve(kBenchmarkTrials);

    float* output = nullptr;
    checkCuda(
        cudaMalloc(&output, static_cast<size_t>(size) * size * sizeof(float)),
        "cudaMalloc output"
    );

    for (int trial = 0; trial < kBenchmarkTrials; ++trial)
    {
        checkCuda(cudaDeviceSynchronize(), "pre-trial synchronization");
        const auto start = std::chrono::steady_clock::now();

        implementation.compute(input, Q, K, V, size, size, size, output);

        const auto end = std::chrono::steady_clock::now();
        const std::chrono::duration<double, std::milli> elapsed = end - start;
        runtimes.push_back(elapsed.count());
    }

    cudaFree(output);
    return runtimes;
}

void runBenchmarkForSize(std::size_t size)
{
    const size_t elementCount = size * size;
    const auto inputHost = makeRandomMatrix(elementCount);
    const auto qHost = makeRandomMatrix(elementCount);
    const auto kHost = makeRandomMatrix(elementCount);
    const auto vHost = makeRandomMatrix(elementCount);

    float* input = copyToDevice(inputHost, "input");
    float* Q = copyToDevice(qHost, "Q");
    float* K = copyToDevice(kHost, "K");
    float* V = copyToDevice(vHost, "V");

    NaiveAttention naive;
    NaiveCublasAttention naiveCublas;
    FlashAttention flash;

    const auto naiveRuns = benchmarkImplementation(
        naive,
        input,
        Q,
        K,
        V,
        size
    );

    const auto naiveCublasRuns = benchmarkImplementation(
        naiveCublas,
        input,
        Q,
        K,
        V,
        size
    );
    
    const auto flashRuns = benchmarkImplementation(
        flash,
        input,
        Q,
        K,
        V,
        size
    );

    std::cout << std::setw(6) << size
              << "  " << std::setw(18) << averageRuntimeMs(naiveRuns)
              << "  " << std::setw(18) << averageRuntimeMs(naiveCublasRuns)
              << "  " << std::setw(18) << averageRuntimeMs(flashRuns)
              << '\n';

    cudaFree(input);
    cudaFree(Q);
    cudaFree(K);
    cudaFree(V);
}

int main()
{
    std::cout << "Trials: " << kBenchmarkTrials << "\n\n";
    std::cout << std::setw(6) << "Size"
                << "  " << std::setw(18) << "Naive ms"
                << "  " << std::setw(18) << "Naive cuBLAS ms"
                << "  " << std::setw(18) << "Flash ms"
                << '\n';

    for (int size : kMatrixSizes)
    {
        runBenchmarkForSize(size);
    }

    return 0;
}
