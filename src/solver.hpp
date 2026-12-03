#pragma once

#include "linalg.hpp"

namespace cgrad {

void conjugate_gradient(const sparse_matrix<double>& a, const vec<double>& b, vec<double>& out);

}  // namespace cgrad
