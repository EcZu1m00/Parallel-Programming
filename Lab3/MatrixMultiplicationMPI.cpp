#include <mpi.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

double value_for(int row, int col, int seed) {
    return static_cast<double>((row * 17 + col * 13 + seed * 7) % 100) / 10.0;
}

void fill_matrices(std::vector<double>& a, std::vector<double>& b, int n) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            a[static_cast<std::size_t>(i) * n + j] = value_for(i, j, 1);
            b[static_cast<std::size_t>(i) * n + j] = value_for(i, j, 2);
        }
    }
}

void multiply_rows(const std::vector<double>& local_a,
                   const std::vector<double>& b,
                   std::vector<double>& local_c,
                   int local_rows, int n) {
    for (int i = 0; i < local_rows; ++i) {
        for (int k = 0; k < n; ++k) {
            const double aik = local_a[static_cast<std::size_t>(i) * n + k];
            for (int j = 0; j < n; ++j) {
                local_c[static_cast<std::size_t>(i) * n + j] +=
                    aik * b[static_cast<std::size_t>(k) * n + j];
            }
        }
    }
}

bool verify_sample(const std::vector<double>& a,
                   const std::vector<double>& b,
                   const std::vector<double>& c, int n) {
    const int checks = std::min(n, 12);
    for (int t = 0; t < checks; ++t) {
        const int i = (t * 97) % n;
        const int j = (t * 53) % n;
        double expected = 0.0;
        for (int k = 0; k < n; ++k) {
            expected += a[static_cast<std::size_t>(i) * n + k] *
                        b[static_cast<std::size_t>(k) * n + j];
        }
        const double actual = c[static_cast<std::size_t>(i) * n + j];
        if (std::abs(expected - actual) > 1e-8 * std::max(1.0, std::abs(expected))) {
            return false;
        }
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int process_count = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &process_count);

    int n = 0;
    if (rank == 0) {
        if (argc < 2) {
            std::cerr << "Usage: mpirun -np <processes> ./matrix_mpi <matrix_size> [repetitions]\n";
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        n = std::stoi(argv[1]);
    }
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);

    int repetitions = 3;
    if (rank == 0 && argc >= 3) {
        repetitions = std::max(1, std::stoi(argv[2]));
    }
    MPI_Bcast(&repetitions, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (n <= 0) {
        if (rank == 0) std::cerr << "Matrix size must be positive.\n";
        MPI_Finalize();
        return 1;
    }

    std::vector<int> row_counts(process_count);
    std::vector<int> row_displacements(process_count);
    std::vector<int> element_counts(process_count);
    std::vector<int> element_displacements(process_count);

    const int base_rows = n / process_count;
    const int remainder = n % process_count;
    int offset = 0;
    for (int p = 0; p < process_count; ++p) {
        row_counts[p] = base_rows + (p < remainder ? 1 : 0);
        row_displacements[p] = offset;
        element_counts[p] = row_counts[p] * n;
        element_displacements[p] = offset * n;
        offset += row_counts[p];
    }

    const int local_rows = row_counts[rank];
    std::vector<double> a;
    std::vector<double> b(static_cast<std::size_t>(n) * n);
    std::vector<double> c;
    std::vector<double> local_a(static_cast<std::size_t>(local_rows) * n);
    std::vector<double> local_c(static_cast<std::size_t>(local_rows) * n, 0.0);

    if (rank == 0) {
        a.resize(static_cast<std::size_t>(n) * n);
        c.resize(static_cast<std::size_t>(n) * n);
        fill_matrices(a, b, n);
    }

    MPI_Bcast(b.data(), n * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    double total_time = 0.0;
    for (int iteration = 0; iteration < repetitions; ++iteration) {
        std::fill(local_c.begin(), local_c.end(), 0.0);
        MPI_Barrier(MPI_COMM_WORLD);
        const double start = MPI_Wtime();

        MPI_Scatterv(rank == 0 ? a.data() : nullptr, element_counts.data(),
                     element_displacements.data(), MPI_DOUBLE,
                     local_a.data(), element_counts[rank], MPI_DOUBLE,
                     0, MPI_COMM_WORLD);

        multiply_rows(local_a, b, local_c, local_rows, n);

        MPI_Gatherv(local_c.data(), element_counts[rank], MPI_DOUBLE,
                    rank == 0 ? c.data() : nullptr, element_counts.data(),
                    element_displacements.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);

        const double elapsed = MPI_Wtime() - start;
        double max_elapsed = 0.0;
        MPI_Reduce(&elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        if (rank == 0) total_time += max_elapsed;
    }

    if (rank == 0) {
        const double average = total_time / repetitions;
        const bool correct = verify_sample(a, b, c, n);
        std::cout << "size=" << n << ", processes=" << process_count
                  << ", repetitions=" << repetitions
                  << ", average_seconds=" << std::setprecision(8) << average
                  << ", verification=" << (correct ? "PASS" : "FAIL") << '\n';

        std::ofstream out("experiments.csv", std::ios::app);
        if (out) {
            out << n << ',' << process_count << ',' << repetitions << ','
                << std::setprecision(10) << average << ','
                << (correct ? "PASS" : "FAIL") << '\n';
        }
        if (!correct) {
            std::cerr << "Result verification failed.\n";
            MPI_Abort(MPI_COMM_WORLD, 2);
        }
    }

    MPI_Finalize();
    return 0;
}
