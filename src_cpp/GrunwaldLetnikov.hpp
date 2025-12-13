#pragma once
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;

class GLSolverCPP {
public:
  // Constructor
  GLSolverCPP(double alpha);

  /**
   * @brief Computes the Grünwald-Letnikov fractional derivative.
   * Uses zero-copy memory access for high performance.
   * * @param input_array Input NumPy array (1D)
   * @param dt Time step
   * @return py::array_t<double> Resulting derivative array
   */
  py::array_t<double> compute(py::array_t<double> input_array, double dt);

  double get_alpha() const;

private:
  double alpha;
};