#include "linalg.hpp"

#include <cassert>
#include <span>

#include <mpi.h>
#include <cblas.h>

double cgrad::mpi_dot(const std::span<double> r_local,
                      const std::span<double> s_local,
                      MPI_Comm comm) {
    assert(r_local.size() == s_local.size());

    double local_dot = cblas_ddot(r_local.size(), r_local.data(), 1, s_local.data(), 1);

    double global_dot = 0.0;
    MPI_Allreduce(&local_dot, &global_dot, 1, MPI_DOUBLE, MPI_SUM, comm);

    return global_dot;
}
