#pragma once

#include "linalg.hpp"

#include <cstddef>
#include <vector>

#include <mpi.h>

namespace cgrad {

struct solve_info {
    size_t steps;     // iterations performed
    double residual;  // relative residual ||r|| / ||b||
    bool converged;
};

// Solves a x = b with conjugate gradient, starting from x = 0.
//
// `a` is this rank's block of rows, built with the ranges from partition().
// `b` and `out` are full vectors (length a.cols()) on every rank. Stops when
// ||r|| / ||b|| < epsilon or after niter iterations. On return, every rank
// has the full solution in `out`.
//
// Throws std::runtime_error, on every rank at once, if the matrix turns out
// not to be positive definite.
solve_info conjugate_gradient(const sparse_matrix& a,
                              const std::vector<double>& b,
                              std::vector<double>& out,
                              size_t niter,
                              double epsilon,
                              MPI_Comm comm);

}  // namespace cgrad
