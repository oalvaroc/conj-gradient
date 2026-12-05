#include <fstream>
#include <getopt.h>
#include <mpi.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <expected>
#include <format>
#include <print>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "linalg.hpp"
#include "mmio.hpp"
#include "solver.hpp"

namespace {

struct cli_options {
    std::string matrix_path;
    std::string output_path;  // empty: don't write the solution
    size_t max_iter = 1000;
    double tol = 1e-8;
    size_t block_size = 4;
};

void usage(std::FILE* out, std::string_view prog) {
    const cli_options defaults;
    std::println(out, "usage: {} [OPTIONS] FILE\n", prog);
    std::println(out, "Distributed conjugate gradient solver for the SPD matrix in FILE");
    std::println(out, "(Matrix Market coordinate format).\n");
    std::println(out, "Options:");
    std::println(out, "  -b, --block-size N   Blocked-ELL block size (default: {})", defaults.block_size);
    std::println(out, "  -n, --max-iter N     maximum number of iterations (default: {})", defaults.max_iter);
    std::println(out, "  -t, --tol EPS        relative residual tolerance ||r||/||b|| (default: {})", defaults.tol);
    std::println(out, "  -o, --output FILE    write the solution x to FILE (Matrix Market array format)");
    std::println(out, "  -h, --help           show this help and exit");
}

template <typename T>
bool parse_number(std::string_view s, T& out) {
    const char* end = s.data() + s.size();
    auto [ptr, ec] = std::from_chars(s.data(), end, out);
    return ec == std::errc{} && ptr == end;
}

std::expected<cli_options, int> parse_args(int argc, char** argv, bool verbose) {
    static const option long_options[] = {
        {"block-size", required_argument, nullptr, 'b'},
        {"max-iter",   required_argument, nullptr, 'n'},
        {"tol",        required_argument, nullptr, 't'},
        {"output",     required_argument, nullptr, 'o'},
        {"help",       no_argument,       nullptr, 'h'},
        {nullptr,      0,                 nullptr, 0},
    };

    const std::string_view prog = argv[0];
    auto fail = [&](std::string_view msg) {
        if (verbose) {
            if (!msg.empty()) {
                std::println(stderr, "{}: {}", prog, msg);
            }
            std::println(stderr, "Try '{} --help' for more information.", prog);
        }
        return std::unexpected(1);
    };

    opterr = verbose;  // getopt prints its own errors; silence them on other ranks

    cli_options opts;
    int c;
    while ((c = getopt_long(argc, argv, "b:n:t:o:h", long_options, nullptr)) != -1) {
        switch (c) {
            case 'b':
                if (!parse_number(optarg, opts.block_size) || opts.block_size == 0) {
                    return fail("block size must be a positive integer");
                }
                break;
            case 'n':
                if (!parse_number(optarg, opts.max_iter) || opts.max_iter == 0) {
                    return fail("max iterations must be a positive integer");
                }
                break;
            case 't':
                if (!parse_number(optarg, opts.tol) || !(opts.tol > 0.0)) {
                    return fail("tolerance must be a positive number");
                }
                break;
            case 'o':
                opts.output_path = optarg;
                break;
            case 'h':
                if (verbose) {
                    usage(stdout, prog);
                }
                return std::unexpected(0);
            default:  // '?': unknown option or missing argument, already reported by getopt
                return fail("");
        }
    }

    if (argc - optind != 1) {
        return fail("expected exactly one matrix FILE");
    }
    opts.matrix_path = argv[optind];

    return opts;
}

// Builds the test problem and solves it. The right-hand side is b = A * x*
// with the known solution x* = (1, ..., 1), so the true error of the result
// can be measured, not just the residual.
int run(const cli_options& opts, int rank, int nproc) {
    std::ifstream file(opts.matrix_path);
    if (!file) {
        throw std::runtime_error(std::format("cannot open '{}'", opts.matrix_path));
    }

    // setup: each rank reads and stores only its own block of rows
    cgrad::mm_parser parser(file);
    const size_t n = parser.rows();
    const auto [begin, end] = cgrad::partition(n, opts.block_size,
                                               static_cast<size_t>(rank), static_cast<size_t>(nproc));
    const cgrad::sparse_matrix a(parser.entries(begin, end), begin, end, n, opts.block_size);

    // b = A * x*, computed with the same distributed matvec as the solver
    std::vector<double> x_star(a.padded_cols(), 0.0);
    std::fill_n(x_star.begin(), n, 1.0);
    std::vector<double> b(n);
    cgrad::matvec(a, x_star, std::span(b).subspan(begin, end - begin));
    cgrad::mpi_allgather_rows(b, opts.block_size, MPI_COMM_WORLD);

    // solve, timed: start together, and the solve takes as long as the slowest rank
    std::vector<double> x(n);
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    const auto info = cgrad::conjugate_gradient(a, b, x, opts.max_iter, opts.tol, MPI_COMM_WORLD);
    const double local_elapsed = MPI_Wtime() - start;

    double elapsed = 0.0;
    MPI_Reduce(&local_elapsed, &elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank != 0) {
        return 0;
    }

    double error = 0.0;  // max |x - x*|
    for (size_t i = 0; i < n; i++) {
        error = std::max(error, std::abs(x[i] - x_star[i]));
    }

    std::println("matrix:     {} ({} x {}, {} stored entries)", opts.matrix_path, n, n, parser.nnz());
    std::println("ranks:      {}, block size {}", nproc, opts.block_size);
    std::println("converged:  {} after {} iterations", info.converged ? "yes" : "NO", info.steps);
    std::println("residual:   {:.3e} (||r|| / ||b||)", info.residual);
    std::println("error:      {:.3e} (max |x - x*|)", error);
    std::println("time:       {:.6f} s ({:.3e} s/iteration)",
                 elapsed, info.steps > 0 ? elapsed / static_cast<double>(info.steps) : 0.0);

    if (!opts.output_path.empty()) {
        std::ofstream out(opts.output_path);
        cgrad::mm_write_vector(out, x);
        if (!out) {
            throw std::runtime_error(std::format("cannot write '{}'", opts.output_path));
        }
    }
    return info.converged ? 0 : 2;
}

}  // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int nproc = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nproc);

    auto opts = parse_args(argc, argv, rank == 0);
    if (!opts) {
        MPI_Finalize();
        return opts.error();
    }

    int status = 0;
    try {
        status = run(*opts, rank, nproc);
    } catch (const std::exception& e) {
        // other ranks may be waiting in a collective: MPI_Abort stops them all
        std::println(stderr, "{}: rank {}: error: {}", argv[0], rank, e.what());
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    MPI_Finalize();
    return status;
}
