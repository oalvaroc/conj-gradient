#include "mmio.hpp"

#include <cstddef>
#include <format>
#include <ios>
#include <istream>
#include <ostream>
#include <print>
#include <span>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>


cgrad::mm_parser::mm_parser(std::istream& in) : in_(in) {
    std::string header;
    if (!std::getline(in_, header)) {
        throw std::runtime_error("cannot read Matrix Market header");
    }
    if (!header.contains("matrix coordinate real symmetric")) {
        throw std::runtime_error("expected SPD matrix");
    }

    // ignore comments %
    constexpr auto max_size = std::numeric_limits<std::streamsize>::max();
    while (in_.peek() == '%') {
        in_.ignore(max_size, '\n');
    }

    // size line: rows cols nnz
    if (!(in_ >> rows_ >> cols_ >> nnz_)) {
        throw std::runtime_error("malformed size line");
    }
    if (rows_ != cols_) {
        throw std::runtime_error("expected a square matrix");
    }
}

std::vector<cgrad::mm_entry> cgrad::mm_parser::entries(size_t row_begin, size_t row_end) {
    if (consumed_) {
        throw std::logic_error("mm_parser::entries() can only be called once");
    }
    consumed_ = true;

    if (row_begin > row_end || row_end > rows_) {
        throw std::invalid_argument(
            std::format("invalid row range [{}, {}) for {} rows", row_begin, row_end, rows_));
    }
    auto in_range = [&](size_t row) { return row_begin <= row && row < row_end; };

    std::vector<cgrad::mm_entry> entries;
    size_t nread = 0;
    size_t row, col;
    double value;
    while (in_ >> row >> col >> value) {
        nread++;

        // Matrix Market indices are 1-based
        if (row < 1 || row > rows_ || col < 1 || col > cols_) {
            throw std::runtime_error(std::format("entry {} out of bounds: ({}, {})", nread, row, col));
        }
        row--;
        col--;

        if (in_range(row)) {
            entries.push_back({.row = row, .col = col, .value = value});
        }
        // symmetric files store only one triangle: (i, j) also stands for (j, i)
        if (row != col && in_range(col)) {
            entries.push_back({.row = col, .col = row, .value = value});
        }
    }

    // the loop stops on end of file (fine) or on a parse error (not fine)
    if (!in_.eof()) {
        throw std::runtime_error(std::format("malformed entry after entry {}", nread));
    }
    if (nread != nnz_) {
        throw std::runtime_error(std::format("expected {} entries, read {}", nnz_, nread));
    }

    return entries;
}

void cgrad::mm_write_vector(std::ostream& out, std::span<const double> v) {
    std::println(out, "%%MatrixMarket matrix array real general");
    std::println(out, "{} 1", v.size());
    for (double x : v) {
        std::println(out, "{:.17g}", x);
    }
}
