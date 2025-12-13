#pragma once

#include <functional> // Required for std::function
#include <vector>

/**
 * @brief Solves a Fractional Differential Equation (FDE) numerically.
 * * Implements the explicit Grünwald-Letnikov predictor scheme for equations
 * of the form: D^alpha y(t) = f(t, y).
 * * @param func The source function f(t, y).
 * @param t_start Start time.
 * @param t_end End time.
 * @param dt Time step size.
 * @param y0 Initial condition y(t0).
 * @param alpha Fractional order (0 < alpha < 2).
 * @return std::vector<double> The solution vector y(t).
 */
std::vector<double> solve_fde_cpp(std::function<double(double, double)> func,
                                  double t_start, double t_end, double dt,
                                  double y0, double alpha);