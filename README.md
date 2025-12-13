# FracPy: High-Performance Fractional Calculus Library

**FracPy** is a Python library designed for numerical and symbolic fractional calculus. It is built for performance, utilizing a **C++ backend** with **Zero-Copy** memory mechanisms to accelerate computationally intensive operations like fractional differentiation and FDE solving.

Whether you are a researcher working on viscoelasticity, control theory, or anomalous diffusion, FracPy provides a simple yet powerful interface.

---

## 🚀 Key Features

* **Hybrid Architecture:** Python for ease of use, C++ (Pybind11) for raw speed.
* **High Performance:** Implements **O(N²)** algorithms (Grünwald-Letnikov, Caputo) in C++ with multi-threading support (GIL-free loops).
* **Zero-Copy:** Data is processed directly in memory without redundant copying between Python and C++.
* **Symbolic Support:** Built-in wrapper around `SymPy` for exact analytical solutions.
* **Easy API:** Switch between 'Grünwald-Letnikov' and 'Caputo' methods with a single parameter.

---

## 🛠 Installation

This project is built with modern standards (`scikit-build-core`) and is designed to be installed using **uv**.

### From Source
You can install the package directly from the repository:

```bash
# Clone the repository
git clone [https://github.com/YOUR_USERNAME/fracpy.git](https://github.com/YOUR_USERNAME/fracpy.git)
cd fracpy

# Install using uv (Recommended)
uv pip install .
````

*Note: The installation process will automatically compile the C++ extensions.*

-----

## ⚡ Quick Start

### 1\. Numerical Fractional Derivative

Compute the fractional derivative ($D^\alpha$) of a dataset.

```python
import numpy as np
import fracpy

# Create a sample signal (e.g., f(t) = t^2)
t = np.linspace(0, 5, 100)
y = t**2
dt = t[1] - t[0]

# Compute 0.5th order derivative using Grünwald-Letnikov method
# The C++ backend automatically accelerates this.
dy_gl = fracpy.diff(y, dt, alpha=0.5, method='gl')

# Compute using Caputo method (L1 Scheme)
dy_caputo = fracpy.diff(y, dt, alpha=0.5, method='caputo')

print(f"Result shape: {dy_gl.shape}")
```

### 2\. Solving Fractional Differential Equations (FDE)

Solve initial value problems of the form:
$$D^\alpha y(t) = f(t, y)$$

```python
from fracpy import solve_fde

# Define the source function f(t, y)
# Example: Simple decay dy/dt^0.9 = -y
def system_dynamics(t, y):
    return -y

# Simulation parameters
t_eval = np.linspace(0, 10, 1000)
y0 = 1.0  # Initial condition
alpha = 0.9

# Solve
y_sol = solve_fde(system_dynamics, t_eval, y0, alpha)
```

### 3\. Symbolic Differentiation

Verify your numerical results with exact symbolic formulas.

```python
from fracpy import diff_symbolic

# Compute symbolic derivative of t^2 for alpha=0.5
expr = diff_symbolic("t**2", alpha=0.5)

print(f"Symbolic Result: {expr}")
# Output: 1.50450555612734*t**1.5  (Approximation of Gamma terms)
```

-----

## 🔬 Under the Hood

FracPy is not just a pure Python implementation. It acts as a high-level wrapper around a compiled **C++ Engine**.

| Component | Technology | Role |
|-----------|------------|------|
| **Interface** | Python 3.11+ | User API, Error Handling, Symbolic Math |
| **Backend** | C++14 | Heavy computation (Convolution, Weight generation) |
| **Binding** | Pybind11 | Zero-overhead communication between Python & C++ |

When you call `fracpy.diff`, the library checks for the C++ backend. If available, it passes the memory pointers of your NumPy array directly to C++ (Zero-Copy), performs the heavy loop calculations releasing the GIL, and returns the result instantly.

-----

## 🤝 Contributing

Contributions are welcome\! If you find a bug or want to add a new method (e.g., Riemann-Liouville, Atangana-Baleanu):

1.  Fork the repository.
2.  Create a feature branch.
3.  Submit a Pull Request.

-----

*FracPy - Engineered for Precision and Speed.*

```