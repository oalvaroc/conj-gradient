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
#include <vector>

#include <mpi.h>
#include <cblas.h>

namespace cgrad {

sparse_matrix::sparse_matrix(const std::vector<cgrad::mm_entry>& entries,
                             size_t row_begin,
                             size_t row_end,
                             size_t ncols,
                             size_t block_size)
    : rows_(row_end - row_begin),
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

}  // namespace cgrad


double cgrad::mpi_dot(const std::span<double> r_local,
                      const std::span<double> s_local,
                      MPI_Comm comm) {
    assert(r_local.size() == s_local.size());

    double local_dot = cblas_ddot(r_local.size(), r_local.data(), 1, s_local.data(), 1);

    double global_dot = 0.0;
    MPI_Allreduce(&local_dot, &global_dot, 1, MPI_DOUBLE, MPI_SUM, comm);

    return global_dot;
}
