#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

struct View {
    double minReal, maxReal, minImag, maxImag;
};

static View getView(int view) {
    if (view == 2) return {-0.80, -0.70, 0.05, 0.15};
    return {-2.0, 1.0, -1.125, 1.125};
}

static std::uint8_t mandelbrotPixel(int x, int y, int width, int height,
                                    const View& view, int maxIterations) {
    const double cr = view.minReal + (static_cast<double>(x) / width) * (view.maxReal - view.minReal);
    const double ci = view.maxImag - (static_cast<double>(y) / height) * (view.maxImag - view.minImag);
    double zr = 0.0, zi = 0.0;
    int iteration = 0;
    while (zr * zr + zi * zi <= 4.0 && iteration < maxIterations) {
        const double nextZr = zr * zr - zi * zi + cr;
        zi = 2.0 * zr * zi + ci;
        zr = nextZr;
        ++iteration;
    }
    return static_cast<std::uint8_t>((255LL * iteration) / maxIterations);
}

static void calculateRows(std::vector<std::uint8_t>& image, int width, int height,
                          const View& view, int maxIterations, int threadId,
                          int threadCount, const std::string& schedule) {
    if (schedule == "cyclic") {
        // Static cyclic decomposition: each thread receives every threadCount-th row.
        for (int y = threadId; y < height; y += threadCount)
            for (int x = 0; x < width; ++x)
                image[static_cast<std::size_t>(y) * width + x] =
                    mandelbrotPixel(x, y, width, height, view, maxIterations);
    } else {
        // Contiguous block decomposition, as in the initial assignment step.
        const int rowsPerThread = height / threadCount;
        const int first = threadId * rowsPerThread;
        const int last = (threadId == threadCount - 1) ? height : first + rowsPerThread;
        for (int y = first; y < last; ++y)
            for (int x = 0; x < width; ++x)
                image[static_cast<std::size_t>(y) * width + x] =
                    mandelbrotPixel(x, y, width, height, view, maxIterations);
    }
}

int main(int argc, char** argv) {
    if (argc < 6) {
        std::cerr << "Usage: " << argv[0]
                  << " <size> <threads> <block|cyclic> <view:1|2> <iterations> [csv]\n";
        return 1;
    }
    const int size = std::max(1, std::atoi(argv[1]));
    const int threadCount = std::max(1, std::atoi(argv[2]));
    const std::string schedule = argv[3];
    const int viewNumber = std::atoi(argv[4]);
    const int maxIterations = std::max(1, std::atoi(argv[5]));
    if (schedule != "block" && schedule != "cyclic") {
        std::cerr << "Schedule must be block or cyclic\n";
        return 1;
    }

    const int width = size, height = size;
    const View view = getView(viewNumber);
    std::vector<std::uint8_t> image(static_cast<std::size_t>(width) * height);
    std::vector<double> threadTimes(static_cast<std::size_t>(threadCount), 0.0);
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(threadCount));

    const auto start = std::chrono::steady_clock::now();
    for (int id = 0; id < threadCount; ++id) {
        workers.emplace_back([&, id]() {
            const auto threadStart = std::chrono::steady_clock::now();
            calculateRows(image, width, height, view, maxIterations, id, threadCount, schedule);
            const auto threadEnd = std::chrono::steady_clock::now();
            threadTimes[static_cast<std::size_t>(id)] =
                std::chrono::duration<double, std::milli>(threadEnd - threadStart).count();
        });
    }
    for (auto& worker : workers) worker.join();
    const auto finish = std::chrono::steady_clock::now();
    const double elapsedMs = std::chrono::duration<double, std::milli>(finish - start).count();

    // Observable checksum prevents the generated image from being treated as dead work.
    std::uint64_t checksum = 0;
    for (std::size_t i = 0; i < image.size(); ++i) checksum += image[i];
    const double maxThreadMs = *std::max_element(threadTimes.begin(), threadTimes.end());

    std::cout << std::fixed << std::setprecision(6)
              << "size=" << size << " threads=" << threadCount
              << " schedule=" << schedule << " view=" << viewNumber
              << " elapsed_ms=" << elapsedMs << " max_thread_ms=" << maxThreadMs
              << " checksum=" << checksum << " thread_ms=";
    for (int i = 0; i < threadCount; ++i) {
        if (i) std::cout << ':';
        std::cout << threadTimes[static_cast<std::size_t>(i)];
    }
    std::cout << '\n';
    return 0;
}
