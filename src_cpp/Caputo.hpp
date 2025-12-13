#pragma once
#include <pybind11/numpy.h> // NumPy support
#include <pybind11/pybind11.h>

namespace py = pybind11;

class CaputoSolverCPP {
public:
  // Constructor
  CaputoSolverCPP(double alpha);

  /**
   * @brief Computes the fractional derivative using the L1 scheme.
   * Uses Zero-Copy mechanism for high performance.
   * * @param input_array Input NumPy array (1D)
   * @param dt Time step
   * @return py::array_t<double> Resulting derivative array
   */
  py::array_t<double> compute(py::array_t<double> input_array, double dt);

  double get_alpha() const;

private:
  double alpha;
};