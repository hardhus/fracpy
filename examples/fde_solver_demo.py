"""
Fractional Differential Equation (FDE) Solver Demo.

This example demonstrates the difference between standard exponential decay
and fractional 'anomalous' decay (Mittag-Leffler function).

Equation Solved:
    D^0.5 y(t) = -y(t),  y(0) = 1

Key Concept:
    Fractional systems exhibit 'Heavy Tail' behavior (Long Memory), meaning 
    they relax much slower than standard exponential systems. This is crucial 
    for modeling biological decay, financial volatility, and viscoelasticity.
"""

import numpy as np
import matplotlib.pyplot as plt
from fracpy import solve_fde

def main():
    print("--- FDE Solver Demo: Anomalous Decay ---")
    
    # 1. Define the System: D^alpha y = f(t, y)
    def decay_model(t, y):
        return -y 

    # 2. Simulation Parameters
    dt = 0.1
    t_end = 20  # Long duration to observe the tail effect
    t = np.arange(0, t_end, dt)
    y0 = 1.0
    alpha = 0.5  # Semi-derivative (Half-order)

    # 3. Solve using FracPy (Fractional)
    print(f"Solving fractional system (Alpha={alpha})...")
    # solve_fde automatically uses C++ backend if available
    y_fractional = solve_fde(decay_model, t, y0, alpha)

    # 4. Standard Solution for Comparison (Exponential)
    # For Alpha=1, the solution is exactly e^(-t)
    y_standard = np.exp(-t)

    # Compare Final Values
    print(f"\nValues at t={t_end}:")
    print(f"  Standard Model (Exp):   {y_standard[-1]:.6f} (Almost Zero)")
    print(f"  Fractional Model (ML):  {y_fractional[-1]:.6f} (Still significant)")

    # 5. Visualization
    plt.figure(figsize=(10, 6))
    
    plt.plot(t, y_standard, 'r--', linewidth=1.5, label='Standard Decay ($e^{-t}$)')
    plt.plot(t, y_fractional, 'b-', linewidth=2.5, label=f'Fractional Decay (Mittag-Leffler, α={alpha})')
    
    plt.title(f"Memory Effect: Standard vs Fractional Decay", fontsize=14)
    plt.xlabel("Time (t)", fontsize=12)
    plt.ylabel("System State y(t)", fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True, linestyle=':', alpha=0.5)
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()