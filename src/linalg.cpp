#include "linalg.hpp"
#include "mmio.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <format>
#include <iterator>
#include <set>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <mpi.h>
#include <cblas.h>

namespace cgrad {

std::pair<size_t, size_t> partition(size_t nrows, size_t block_size, size_t rank, size_t nproc) {
    const size_t nblocks = (nrows + block_size - 1) / block_size;  // round up: partial last block counts
    const size_t blocks_per_rank = nblocks / nproc;
    const size_t remainder = nblocks % nproc;  // the first `remainder` ranks get one more block row

    // ranks before us own `blocks_per_rank` each, plus one extra for each of them below `remainder`
    const size_t block_begin = rank * blocks_per_rank + std::min(rank, remainder);
    const size_t block_end = block_begin + blocks_per_rank + (rank < remainder ? 1 : 0);
    // n=5, b=1, nproc=3:
    // rank 0 => [0, 2[
    // rank 1 => [2, 4[
    // rank 2 => [4, 5[

    // convert to rows; clamp because the last block may be partial
    return {std::min(block_begin * block_size, nrows),
            std::min(block_end * block_size, nrows)};
}

sparse_matrix::sparse_matrix(const std::vector<cgrad::mm_entry>& entries,
                             size_t row_begin,
                             size_t row_end,
                             size_t ncols,
                             size_t block_size)
    : row_begin_(row_begin),
      rows_(row_end - row_begin),
      cols_(ncols),
      block_size_(block_size),
      block_rows_(block_size == 0 ? 0 : (rows_ + block_size - 1) / block_size) {
    if (block_size == 0) {
        throw std::invalid_argument("block size must be positive");
    }
    if (row_begin > row_end) {
        throw std::invalid_argument("invalid row range");
    }
    for (const auto& e : entries) {
        if (e.row < row_begin || e.row >= row_end || e.col >= ncols) {
            throw std::invalid_argument(
                std::format("entry ({}, {}) outside rows [{}, {}) and {} columns",
                            e.row, e.col, row_begin, row_end, ncols));
        }
    }

    // 1. Find the distinct non-zero block columns of each block row.
    std::vector<std::set<size_t>> block_cols(block_rows_);
    for (const auto& e : entries) {
        block_cols[(e.row - row_begin) / block_size].insert(e.col / block_size);
    }
    for (const auto& cols : block_cols) {
        blocks_per_row_ = std::max(blocks_per_row_, cols.size());
    }

    // 2. Column indices: one row of `blocks_per_row_` slots per block row.
    col_ind_.assign(block_rows_ * blocks_per_row_, padding);
    for (size_t i = 0; i < block_rows_; i++) {
        std::ranges::copy(block_cols[i], col_ind_.begin() + i * blocks_per_row_);
    }

    // 3. Values: place every entry in its block, inside the dense
    //    padded_rows() x ell_cols() row-major array.
    values_.assign(padded_rows() * ell_cols(), 0.0);
    for (const auto& e : entries) {
        const size_t row = e.row - row_begin;
        const auto& cols = block_cols[row / block_size];
        // slot = position of the block column within its (sorted) block row
        const size_t slot = std::distance(cols.begin(), cols.find(e.col / block_size));
        values_[row * ell_cols() + slot * block_size + e.col % block_size] += e.value;
    }
}

double mpi_dot(std::span<const double> r_local,
               std::span<const double> s_local,
               MPI_Comm comm) {
    assert(r_local.size() == s_local.size());

    double local_dot = cblas_ddot(r_local.size(), r_local.data(), 1, s_local.data(), 1);

    double global_dot = 0.0;
    MPI_Allreduce(&local_dot, &global_dot, 1, MPI_DOUBLE, MPI_SUM, comm);

    return global_dot;
}

void matvec(const sparse_matrix& a_local, std::span<const double> v_full, std::span<double> out_local) {
    assert(v_full.size() == a_local.padded_cols());
    assert(out_local.size() == a_local.rows());

    const size_t b = a_local.block_size();
    const size_t ell_cols = a_local.ell_cols();
    const auto col_ind = a_local.col_ind();
    const auto values = a_local.values();

    std::ranges::fill(out_local, 0.0);
    for (size_t i = 0; i < a_local.block_rows(); i++) {
        // the last block row may be partial: compute only its real rows, so
        // the padding rows are never written to out_local
        const size_t nrows = std::min(b, a_local.rows() - i * b);
        double* y = out_local.data() + i * b;

        for (size_t k = 0; k < a_local.blocks_per_row(); k++) {
            const size_t block_col = col_ind[i * a_local.blocks_per_row() + k];
            if (block_col == sparse_matrix::padding) {
                continue;
            }
            // the block is a submatrix of `values`: lda = ell_cols skips the
            // other blocks of the block row, so BLAS uses it in place
            const double* block = values.data() + i * b * ell_cols + k * b;
            const double* x = v_full.data() + block_col * b;

            // y += block * x
            cblas_dgemv(CblasRowMajor, CblasNoTrans, nrows, b, 1.0, block, ell_cols, x, 1, 1.0, y, 1);
        }
    }
}

void mpi_allgather_rows(std::span<double> v, size_t block_size, MPI_Comm comm) {
    int rank = 0;
    int nproc = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &nproc);

    // how many rows each rank owns, and where they start: the same ranges
    // used to split the matrix
    std::vector<int> counts(nproc);
    std::vector<int> displs(nproc);
    for (int r = 0; r < nproc; r++) {
        auto [begin, end] = partition(v.size(), block_size, r, nproc);
        counts[r] = static_cast<int>(end - begin);
        displs[r] = static_cast<int>(begin);
    }

    // MPI_IN_PLACE: each rank's rows are already in place in `v`, so there is
    // no separate send buffer
    MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL,
                   v.data(), counts.data(), displs.data(), MPI_DOUBLE, comm);
}

}  // namespace cgrad
