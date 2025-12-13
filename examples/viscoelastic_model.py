"""
Viscoelastic Material Modeling (Stress Relaxation).

This example simulates the behavior of 'memory' materials (polymers, biological tissues, gels)
using fractional calculus (Scott-Blair Model).

Scenario:
    A material is suddenly stretched by 10% at t=1.0s (Strain Step) and held constant.
    - Standard materials (Springs) maintain constant stress.
    - Viscoelastic materials 'relax' over time.
    - The fractional order (alpha) determines the rate of relaxation.
"""

import numpy as np
import matplotlib.pyplot as plt
from fracpy import GLDerivative
from fracpy.numeric.utils import step_function

def main():
    print("--- Viscoelastic Stress Relaxation Simulation ---")

    # 1. Simulation Setup
    dt = 0.05
    t_end = 10.0
    t = np.arange(0, t_end, dt)
    
    # 2. Input Generation (Strain)
    # Apply a sudden 10% strain at t=1.0s
    strain_magnitude = 10.0 
    strain = step_function(t, t_start=1.0, magnitude=strain_magnitude)
    
    # 3. Model Parameters (Physical Meaning of Alpha)
    # Alpha = 0.0 -> Pure Solid (Spring / Hooke's Law) -> No relaxation
    # Alpha = 1.0 -> Pure Fluid (Dashpot / Newtonian) -> Instant relaxation
    # 0 < Alpha < 1 -> Viscoelastic (Memory Foam, Gel, Dough)
    alphas = [0.2, 0.5, 0.8]
    
    # 4. Computation and Visualization
    plt.figure(figsize=(12, 7))
    
    # Plot Input (Strain)
    plt.plot(t, strain, 'k--', linewidth=2, label='Input: Strain ($\epsilon$)', alpha=0.6)
    
    print(f"Simulating for {len(t)} time steps...")

    for alpha in alphas:
        # Initialize FracPy Operator
        # Stress is proportional to fractional derivative of Strain: σ ~ D^α(ε)
        solver = GLDerivative(alpha=alpha)
        
        # Compute Stress
        stress = solver(strain, dt)
        
        plt.plot(t, stress, linewidth=2, label=f'Material Type (α={alpha})')
        print(f" -> Computed stress profile for alpha={alpha}")

    # Plot Styling
    plt.title("Scott-Blair Model: Stress Relaxation", fontsize=14)
    plt.xlabel("Time (s)", fontsize=12)
    plt.ylabel("Stress ($\sigma$)", fontsize=12)
    plt.legend(loc='upper right', frameon=True)
    plt.grid(True, linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    plt.show()
    
    print("\nConclusion:")
    print("As alpha approaches 1 (fluid-like), the material 'forgets' the stress much faster.")
    print("As alpha approaches 0 (solid-like), the material maintains the stress longer.")

if __name__ == "__main__":
    main()