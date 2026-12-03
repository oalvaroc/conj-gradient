#pragma once

#include <span>
#include <vector>

#include <mpi.h>

namespace cgrad {

template <typename T>
using vec = std::vector<T>;

template <typename T>
class sparse_matrix {};

double mpi_dot(const std::span<double> r_local, const std::span<double> s_local, MPI_Comm comm);

}  // namespace cgrad
