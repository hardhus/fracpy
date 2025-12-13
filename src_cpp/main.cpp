#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>


// Include backend headers
#include "Caputo.hpp"
#include "FDESolver.hpp"
#include "GrunwaldLetnikov.hpp" // İsim güncellendi!


namespace py = pybind11;

// Define the Python module
PYBIND11_MODULE(_fracpy_backend, m) {
  m.doc() = "FracPy C++ High Performance Backend";

  // 1. Bind Grünwald-Letnikov Solver Class
  py::class_<GLSolverCPP>(m, "GLSolverCPP")
      .def(py::init<double>(), "Constructor with alpha parameter")
      .def("compute", &GLSolverCPP::compute,
           "Computes the GL fractional derivative (Zero-Copy)")
      .def_property_readonly("alpha", &GLSolverCPP::get_alpha,
                             "Get the alpha value");

  // 2. Bind Caputo Solver Class
  py::class_<CaputoSolverCPP>(m, "CaputoSolverCPP")
      .def(py::init<double>(), "Constructor with alpha parameter")
      .def("compute", &CaputoSolverCPP::compute,
           "Computes the Caputo fractional derivative (L1 Scheme)")
      .def_property_readonly("alpha", &CaputoSolverCPP::get_alpha,
                             "Get the alpha value");

  // 3. Bind FDE Solver Function
  m.def(
      "solve_fde", &solve_fde_cpp,
      "Numerically solves fractional differential equations using C++ backend");
}