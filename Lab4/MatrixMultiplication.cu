#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Matrix = std::vector<int64_t>;

struct BlockConfig {
    int x;
    int y;
};

#define CUDA_CHECK(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        std::ostringstream msg__; \
        msg__ << "CUDA error at " << __FILE__ << ":" << __LINE__ \
              << " - " << cudaGetErrorString(err__); \
        throw std::runtime_error(msg__.str()); \
    } \
} while (0)

__global__ void matrixMultiplyKernel(
    const int64_t* A, const int64_t* B, int64_t* C, int n)
{
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < n && col < n) {
        int64_t sum = 0;
        for (int k = 0; k < n; ++k) {
            sum += A[static_cast<size_t>(row) * n + k] *
                   B[static_cast<size_t>(k) * n + col];
        }
        C[static_cast<size_t>(row) * n + col] = sum;
    }
}

Matrix generateMatrix(int n, uint32_t seed)
{
    std::mt19937 generator(seed);
    std::uniform_int_distribution<int> distribution(-9, 9);
    Matrix matrix(static_cast<size_t>(n) * n);
    for (auto& value : matrix) value = distribution(generator);
    return matrix;
}

void saveMatrix(const std::string& filename, const Matrix& matrix, int n)
{
    std::ofstream file(filename);
    if (!file) throw std::runtime_error("Cannot create file: " + filename);

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (j) file << ' ';
            file << matrix[static_cast<size_t>(i) * n + j];
        }
        file << '\n';
    }
}

Matrix loadMatrix(const std::string& filename, int n)
{
    std::ifstream file(filename);
    if (!file) throw std::runtime_error("Cannot open file: " + filename);

    Matrix matrix(static_cast<size_t>(n) * n);
    for (auto& value : matrix) {
        if (!(file >> value))
            throw std::runtime_error("Invalid matrix data in: " + filename);
    }
    return matrix;
}

// Совместимо с форматом и генератором входных матриц Lab2.
void prepareInputFiles(int n)
{
    const std::string fileA = "data/matrixA_" + std::to_string(n) + ".txt";
    const std::string fileB = "data/matrixB_" + std::to_string(n) + ".txt";

    if (!fs::exists(fileA) || !fs::exists(fileB)) {
        std::cout << "Input files not found; generating Lab2-compatible data for N="
                  << n << '\n';
        saveMatrix(fileA, generateMatrix(n, static_cast<uint32_t>(n)), n);
        saveMatrix(fileB, generateMatrix(n, static_cast<uint32_t>(n + 10000)), n);
    }
}

struct ExperimentRow {
    int n, bx, by;
    double kernelMs, totalMs;
    uint64_t operations;
};

ExperimentRow runExperiment(
    const Matrix& A, const Matrix& B, int n, BlockConfig cfg)
{
    const size_t bytes = static_cast<size_t>(n) * n * sizeof(int64_t);
    int64_t *dA = nullptr, *dB = nullptr, *dC = nullptr;

    const auto totalStart = std::chrono::steady_clock::now();

    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMalloc(&dB, bytes));
    CUDA_CHECK(cudaMalloc(&dC, bytes));
    CUDA_CHECK(cudaMemcpy(dA, A.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, B.data(), bytes, cudaMemcpyHostToDevice));

    dim3 block(cfg.x, cfg.y);
    dim3 grid((n + cfg.x - 1) / cfg.x, (n + cfg.y - 1) / cfg.y);

    // Прогрев: первый запуск может включать накладные расходы инициализации.
    matrixMultiplyKernel<<<grid, block>>>(dA, dB, dC, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start{}, stop{};
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    constexpr int repetitions = 5;
    std::vector<float> timings;
    timings.reserve(repetitions);

    for (int r = 0; r < repetitions; ++r) {
        CUDA_CHECK(cudaEventRecord(start));
        matrixMultiplyKernel<<<grid, block>>>(dA, dB, dC, n);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float elapsed = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed, start, stop));
        timings.push_back(elapsed);
    }

    std::sort(timings.begin(), timings.end());
    const double medianKernelMs = timings[timings.size() / 2];

    Matrix C(static_cast<size_t>(n) * n);
    CUDA_CHECK(cudaMemcpy(C.data(), dC, bytes, cudaMemcpyDeviceToHost));

    const auto totalFinish = std::chrono::steady_clock::now();
    const double totalMs =
        std::chrono::duration<double, std::milli>(totalFinish - totalStart).count();

    const std::string resultName =
        "results/result_" + std::to_string(n) + "_block_" +
        std::to_string(cfg.x) + "x" + std::to_string(cfg.y) + ".txt";
    saveMatrix(resultName, C, n);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));

    return { n, cfg.x, cfg.y, medianKernelMs, totalMs, 2ULL * n * n * n };
}

int main()
{
    try {
        fs::create_directories("data");
        fs::create_directories("results");

        int device = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

        std::cout << "CUDA matrix multiplication experiments\n"
                  << "GPU: " << prop.name << "\n"
                  << "Global memory: " << (prop.totalGlobalMem / (1024 * 1024))
                  << " MiB\n\n";

        const std::vector<int> sizes = {200, 400, 800, 1200, 1600, 2000};
        const std::vector<BlockConfig> configs = {
            {8, 8}, {16, 16}, {32, 8}, {32, 16}, {32, 32}
        };

        std::ofstream csv("experiments.csv");
        if (!csv) throw std::runtime_error("Cannot create experiments.csv");
        csv << "size,block_x,block_y,threads,time_kernel_ms,time_total_ms,operations\n";
        csv << std::fixed << std::setprecision(4);

        for (int n : sizes) {
            std::cout << "\n========================================\n"
                      << "Matrix size: " << n << " x " << n << '\n';
            prepareInputFiles(n);

            const Matrix A = loadMatrix(
                "data/matrixA_" + std::to_string(n) + ".txt", n);
            const Matrix B = loadMatrix(
                "data/matrixB_" + std::to_string(n) + ".txt", n);

            for (const auto cfg : configs) {
                const int threads = cfg.x * cfg.y;
                std::cout << "Block " << cfg.x << "x" << cfg.y
                          << " (" << threads << " threads) ... " << std::flush;

                const ExperimentRow row = runExperiment(A, B, n, cfg);
                csv << row.n << ',' << row.bx << ',' << row.by << ','
                    << threads << ',' << row.kernelMs << ',' << row.totalMs
                    << ',' << row.operations << '\n';

                std::cout << row.kernelMs << " ms (kernel), "
                          << row.totalMs << " ms (total)\n";
            }
        }

        std::cout << "\nExperiments completed. See experiments.csv and results/.\n";
    }
    catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
