#include "GrunwaldLetnikov.hpp"
#include "utils.hpp"
#include <cmath>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <vector>

namespace py = pybind11;

// Constructor
GLSolverCPP::GLSolverCPP(double alpha) : alpha(alpha) {}

double GLSolverCPP::get_alpha() const { return alpha; }

// Zero-Copy Implementation using py::array_t
py::array_t<double> GLSolverCPP::compute(py::array_t<double> input_array,
                                         double dt) {

  // 1. Access Input Data (Zero-Copy)
  // Request buffer info to access the raw memory pointer directly.
  // This avoids copying the array from Python to C++.
  py::buffer_info buf_in = input_array.request();
  double *ptr_in = static_cast<double *>(buf_in.ptr);
  size_t n = buf_in.shape[0];

  // Handle empty input
  if (n == 0)
    return py::array_t<double>();

  // 2. Create Output Array (NumPy format)
  // We create an uninitialized array of size n to store the result.
  auto result = py::array_t<double>(n);
  py::buffer_info buf_out = result.request();
  double *ptr_out = static_cast<double *>(buf_out.ptr);

  // 3. Calculate Weights
  // Retrieve pre-calculated GL weights from the utility namespace.
  std::vector<double> w = FracUtils::get_gl_weights(alpha, n);

  // 4. Convolution (Memory Sum)
  double scale = std::pow(dt, -alpha);

  // Release the GIL (Global Interpreter Lock)
  // This is crucial for performance in multi-threaded Python applications.
  // It allows Python to run other threads while C++ performs this heavy loop.
  py::gil_scoped_release release;

  for (size_t i = 0; i < n; ++i) {
    double current_sum = 0.0;

    // GL Formula: Sum( w[k] * y[i-k] )
    // We iterate k from 0 to i (full history).
    // Using ptr_in allows direct memory access without bound-check overhead.
    for (size_t k = 0; k <= i; ++k) {
      current_sum += w[k] * ptr_in[i - k];
    }

    // Write result directly to the output buffer
    ptr_out[i] = current_sum * scale;
  }

  return result;
}