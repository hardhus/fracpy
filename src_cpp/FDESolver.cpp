#include "FDESolver.hpp"
#include "utils.hpp" // Use shared utility for weights
#include <cmath>
#include <iostream>
#include <vector>

std::vector<double> solve_fde_cpp(std::function<double(double, double)> func,
                                  double t_start, double t_end, double dt,
                                  double y0, double alpha) {
  // 1. Setup Time Steps
  size_t n_steps = static_cast<size_t>((t_end - t_start) / dt);

  // 2. Initialize Result Vector
  // Size is n_steps + 1 to include t_start and t_end
  std::vector<double> y(n_steps + 1, 0.0);
  y[0] = y0;

  // 3. Generate Time Vector
  std::vector<double> t(n_steps + 1);
  for (size_t i = 0; i <= n_steps; ++i) {
    t[i] = t_start + i * dt;
  }

  // 4. Prepare GL Weights
  // The solver requires the full history of weights to compute the memory term.
  // We use the optimized function from utils.hpp.
  std::vector<double> w = FracUtils::get_gl_weights(alpha, n_steps + 1);

  // 5. Explicit GL Predictor Loop
  // Formula: y[n] = (dt^alpha * f(t[n-1], y[n-1])) - MemoryTerm
  double dt_pow_alpha = std::pow(dt, alpha);

  for (size_t n = 1; n <= n_steps; ++n) {
    // A. Calculate Memory Term
    // This is the convolution of weights with past values: Sum(w[k] * y[n-k])
    double memory_term = 0.0;
    for (size_t k = 1; k <= n; ++k) {
      memory_term += w[k] * y[n - k];
    }

    // B. Evaluate Source Function
    // Using explicit approach: f is evaluated at the previous step (n-1)
    double f_val = func(t[n - 1], y[n - 1]);

    // C. Compute New Value
    // Since w[0] = 1, the equation simplifies to:
    y[n] = (f_val * dt_pow_alpha) - memory_term;
  }

  return y;
}