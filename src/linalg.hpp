#pragma once

#include "mmio.hpp"
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

#include <mpi.h>

namespace cgrad {

template <typename T>
using vec = std::vector<T>;

// Rows [begin, end) owned by `rank`, aligned to whole block rows.
std::pair<size_t, size_t> partition(size_t nrows, size_t block_size, size_t rank, size_t nproc);

// A rank's block of rows [row_begin, row_end) of a sparse matrix, stored in
// Blocked-ELL format:
// (https://docs.nvidia.com/cuda/archive/12.2.0/cusparse/storage-formats.html#blocked-ellpack-blocked-ell)
//
// - Rows are split into block rows of `block_size` rows; the last one is
//   padded with zero rows if needed.
// - Every block row stores the same number of dense block_size x block_size
//   blocks, `blocks_per_row`: the most any block row needs. Block rows with
//   fewer non-zero blocks are padded.
// - col_ind() holds, for every (block row, slot), the global block column of
//   the block in that slot, or `padding` for a padded slot. Slots are sorted
//   by block column. Size: block_rows() * blocks_per_row().
// - values() is a dense, row-major matrix of padded_rows() x ell_cols(), where
//   ell_cols() = blocks_per_row() * block_size. The block in slot k of block
//   row i is the submatrix starting at row i * block_size, column
//   k * block_size, with leading dimension ell_cols(). Padded slots are zero.
//
// Rows are local (0 is row_begin), columns are global.
class sparse_matrix {
public:
    static constexpr size_t padding = static_cast<size_t>(-1);

    // `entries` must have rows in [row_begin, row_end) and columns in
    // [0, ncols), with global 0-based indices. Duplicate entries are summed.
    sparse_matrix(const std::vector<mm_entry>& entries,
                  size_t row_begin,
                  size_t row_end,
                  size_t ncols,
                  size_t block_size);

    size_t row_begin() const { return row_begin_; }  // first (global) row owned
    size_t rows() const { return rows_; }  // local rows, without padding
    size_t cols() const { return cols_; }  // global columns
    size_t block_size() const { return block_size_; }
    size_t block_rows() const { return block_rows_; }
    size_t blocks_per_row() const { return blocks_per_row_; }
    size_t padded_rows() const { return block_rows_ * block_size_; }
    // columns rounded up to whole blocks: the length a vector multiplied by
    // this matrix must have, so the last (partial) block column stays in bounds
    size_t padded_cols() const { return (cols_ + block_size_ - 1) / block_size_ * block_size_; }
    size_t ell_cols() const { return blocks_per_row_ * block_size_; }

    std::span<const size_t> col_ind() const { return col_ind_; }
    std::span<const double> values() const { return values_; }

private:
    size_t row_begin_;
    size_t rows_;
    size_t cols_;
    size_t block_size_;
    size_t block_rows_;
    size_t blocks_per_row_ = 0;
    std::vector<size_t> col_ind_;
    std::vector<double> values_;
};

// Dot product of two partial vectors: each rank passes its own rows, every
// rank gets the global result.
double mpi_dot(std::span<const double> r_local, std::span<const double> s_local, MPI_Comm comm);

// out_local = a_local * v_full, for this rank's rows only. No communication.
// v_full must have a_local.padded_cols() elements (zeros past cols());
// out_local must have a_local.rows() elements and must not overlap v_full.
void matvec(const sparse_matrix& a_local, std::span<const double> v_full, std::span<double> out_local);

// v is a full vector of v.size() rows, in which every rank has filled in only
// its own rows, as given by partition(v.size(), block_size, ...). Fills in
// all the other rows, so every rank ends up with the complete vector.
void mpi_allgather_rows(std::span<double> v, size_t block_size, MPI_Comm comm);

}  // namespace cgrad
