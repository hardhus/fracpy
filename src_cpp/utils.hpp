#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

// Encapsulate utility functions in a namespace to prevent collisions
namespace FracUtils {

/**
 * @brief Computes Grünwald-Letnikov weights recursively.
 * * Used in: GL Derivative and FDE Solver.
 * Formula: w[0]=1, w[k] = w[k-1] * (1 - (alpha + 1)/k)
 * * @param alpha The fractional order.
 * @param n Number of weights to generate.
 * @return std::vector<double> The computed weights.
 */
inline std::vector<double> get_gl_weights(double alpha, size_t n) {
  std::vector<double> w(n);
  if (n == 0)
    return w;

  w[0] = 1.0;
  for (size_t k = 1; k < n; ++k) {
    w[k] = w[k - 1] * (1.0 - (alpha + 1.0) / k);
  }
  return w;
}

/**
 * @brief Computes L1 approximation weights (Caputo).
 * * Used in: Caputo Derivative.
 * Formula: w[k] = (k+1)^(1-a) - k^(1-a)
 * * @param alpha The fractional order.
 * @param n Number of weights (related to signal length).
 * @return std::vector<double> The computed weights.
 */
inline std::vector<double> get_l1_weights(double alpha, size_t n) {
  std::vector<double> w(n);
  double one_minus_alpha = 1.0 - alpha;

  for (size_t k = 0; k < n; ++k) {
    w[k] = std::pow(k + 1, one_minus_alpha) - std::pow(k, one_minus_alpha);
  }
  return w;
}

} // namespace FracUtils