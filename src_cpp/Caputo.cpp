#include "Caputo.hpp"
#include "utils.hpp"
#include <cmath>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <vector>

namespace py = pybind11;

// Constructor
CaputoSolverCPP::CaputoSolverCPP(double alpha) : alpha(alpha) {}

double CaputoSolverCPP::get_alpha() const { return alpha; }

// Zero-Copy Implementation
py::array_t<double> CaputoSolverCPP::compute(py::array_t<double> input_array,
                                             double dt) {

  // 1. Access Input Data (Zero-Copy)
  // Request buffer info to access the raw memory pointer directly.
  py::buffer_info buf_in = input_array.request();
  double *ptr_in = static_cast<double *>(buf_in.ptr);
  size_t n = buf_in.shape[0];

  // Check for insufficient data
  if (n < 2)
    return py::array_t<double>();

  // 2. Create Output Array (NumPy format)
  auto result = py::array_t<double>(n);
  py::buffer_info buf_out = result.request();
  double *ptr_out = static_cast<double *>(buf_out.ptr);

  // Step 1: Finite Difference (Approximation of 1st derivative)
  // We keep 'dy' as a std::vector because it's an intermediate calculation.
  std::vector<double> dy(n - 1);
  for (size_t i = 0; i < n - 1; ++i) {
    dy[i] = ptr_in[i + 1] - ptr_in[i];
  }

  size_t m = dy.size();

  // Step 2: Calculate L1 Weights
  // Using the shared utility function for consistency.
  std::vector<double> w = FracUtils::get_l1_weights(alpha, m);

  // Release the GIL (Global Interpreter Lock)
  // This allows Python to run other threads while C++ performs heavy
  // computation.
  py::gil_scoped_release release;

  // Step 3: Convolution (Sum( w[k] * dy[i-k] ))
  std::vector<double> result_raw(m, 0.0);

  for (size_t i = 0; i < m; ++i) {
    double sum = 0.0;
    for (size_t k = 0; k <= i; ++k) {
      sum += w[k] * dy[i - k];
    }
    result_raw[i] = sum;
  }

  // Step 4: Scaling and Padding
  // Caputo L1 method involves Gamma function scaling.
  double gamma_val = std::tgamma(2.0 - alpha);
  double scale = 1.0 / (std::pow(dt, alpha) * gamma_val);

  // Write result to output buffer
  // The first element is 0 (padding) to match input length.
  ptr_out[0] = 0.0;

  for (size_t i = 0; i < m; ++i) {
    ptr_out[i + 1] = result_raw[i] * scale;
  }

  return result;
}