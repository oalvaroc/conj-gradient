#include "solver.hpp"
#include "linalg.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

#include <cblas.h>
#include <mpi.h>

// Vector layout:
//   full on every rank:  b, out, p  (the matvec reads all of p)
//   partial (own rows):  r, ap, x   (x lives in this rank's slice of out)
//
// Communication per iteration: two allreduces (the dot products) and one
// allgather (to make p full again). After the loop: one allgather of x.
cgrad::solve_info cgrad::conjugate_gradient(const cgrad::sparse_matrix& a,
                                            const std::vector<double>& b,
                                            std::vector<double>& out,
                                            size_t niter,
                                            double epsilon,
                                            MPI_Comm comm) {
    const size_t n = b.size();
    assert(a.cols() == n);
    assert(out.size() == n);

    const size_t begin = a.row_begin();
    const size_t m = a.rows();  // rows owned by this rank

    // initial guess x0 = 0, so r0 = b - A*x0 = b
    std::ranges::fill(out, 0.0);
    std::span<double> x(out.data() + begin, m);

    // b is full on every rank: its norm needs no communication
    const double b_norm = cblas_dnrm2(n, b.data(), 1);
    if (b_norm == 0.0) {
        return {.steps = 0, .residual = 0.0, .converged = true};  // x = 0 is exact
    }

    std::vector<double> r(b.begin() + begin, b.begin() + begin + m);

    // p0 = r0 = b, which every rank already has in full: no gather needed.
    // p is padded to whole blocks (zeros at the end) for the matvec.
    std::vector<double> p(a.padded_cols(), 0.0);
    std::ranges::copy(b, p.begin());
    std::span<double> p_full(p.data(), n);   // the real rows, without padding
    std::span<double> p_own(p.data() + begin, m);

    std::vector<double> ap(m);

    double r2 = mpi_dot(r, r, comm);
    size_t iter = 0;
    while (iter < niter && std::sqrt(r2) / b_norm >= epsilon) {
        matvec(a, p, ap);

        const double pap = mpi_dot(p_own, ap, comm);
        // every rank gets the same pap from the allreduce, so all ranks
        // throw together instead of some of them waiting in a collective
        if (!(pap > 0.0)) {
            throw std::runtime_error("p'Ap <= 0: matrix is not positive definite");
        }
        const double alpha = r2 / pap;

        cblas_daxpy(m, alpha, p_own.data(), 1, x.data(), 1);   // x += alpha * p
        cblas_daxpy(m, -alpha, ap.data(), 1, r.data(), 1);     // r -= alpha * Ap

        const double r2_old = r2;
        r2 = mpi_dot(r, r, comm);
        const double beta = r2 / r2_old;

        // p = r + beta * p, on own rows; then fill in the other ranks' rows
        cblas_dscal(m, beta, p_own.data(), 1);
        cblas_daxpy(m, 1.0, r.data(), 1, p_own.data(), 1);
        mpi_allgather_rows(p_full, a.block_size(), comm);

        iter++;
    }

    // each rank's rows of x are already in place in out: fill in the rest
    mpi_allgather_rows(out, a.block_size(), comm);

    const double residual = std::sqrt(r2) / b_norm;
    return {
        .steps = iter,
        .residual = residual,
        .converged = residual < epsilon,
    };
}
