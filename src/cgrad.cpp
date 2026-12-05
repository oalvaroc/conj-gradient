#include <fstream>
#include <getopt.h>
#include <mpi.h>

#include <charconv>
#include <cstddef>
#include <cstdio>
#include <expected>
#include <print>
#include <string>
#include <string_view>
#include <system_error>

#include "linalg.hpp"
#include "mmio.hpp"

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

    std::ifstream file(opts->matrix_path);
    cgrad::mm_parser parser(file);
    auto [begin, end] = cgrad::partition(parser.rows(), opts->block_size,
                                         static_cast<size_t>(rank), static_cast<size_t>(nproc));
    auto entries = parser.entries(begin, end);

    std::println("==> rank {}", rank);
    for (auto& entry : entries) {
        std::println("row={} col={} val={:.3g}", entry.row, entry.col, entry.value);
    }

    MPI_Finalize();
    return 0;
}
