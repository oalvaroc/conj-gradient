#pragma once

#include <cstddef>
#include <istream>
#include <ostream>
#include <span>
#include <vector>

namespace cgrad {

struct mm_entry {
    size_t row;  // 0-based
    size_t col;  // 0-based
    double value;
};

// Reads a symmetric, real Matrix Market file in two steps, so the caller can
// learn the dimensions before deciding which rows it wants:
//
//   mm_parser parser(file);               // reads banner and size line
//   auto [begin, end] = partition(parser.rows(), ...);
//   auto entries = parser.entries(begin, end);
//
// The parser reads from `in` as a stream, so `in` must outlive it and
// entries() can be called only once.
class mm_parser {
public:
    explicit mm_parser(std::istream& in);

    size_t rows() const { return rows_; }
    size_t cols() const { return cols_; }
    size_t nnz() const { return nnz_; }  // entries stored in the file (one triangle)

    // Entries whose row is in [row_begin, row_end), with 0-based indices.
    // Symmetric entries are mirrored: a stored (i, j) also yields (j, i).
    std::vector<mm_entry> entries(size_t row_begin, size_t row_end);

private:
    std::istream& in_;
    size_t rows_ = 0;
    size_t cols_ = 0;
    size_t nnz_ = 0;
    bool consumed_ = false;
};

// Writes `v` as a dense n x 1 Matrix Market array, with enough digits to
// read the doubles back exactly.
void mm_write_vector(std::ostream& out, std::span<const double> v);

}  // namespace cgrad
