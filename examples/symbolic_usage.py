"""
Symbolic Fractional Calculus Demo.

This example utilizes FracPy's analytical engine (SymPy wrapper) to compute
exact closed-form fractional derivatives of mathematical expressions.

Use Cases:
    - Deriving theoretical physics equations.
    - Validating numerical results against exact formulas.
"""

from fracpy import diff_symbolic

def demo_computation(expr_str, alpha, description):
    """Helper function to print formatted results."""
    print(f"\n🔹 Example: {description}")
    print(f"   Input Function f(t):  {expr_str}")
    print(f"   Order (alpha):        {alpha}")
    
    # Compute Symbolic Derivative
    result = diff_symbolic(expr_str, alpha=alpha)
    
    print(f"   ✅ Result D^a f(t):     {result}")
    
    # Attempt numerical evaluation if Gamma functions are present
    try:
        numeric_preview = result.evalf(4)
        print(f"   🔢 Approx. Value:       {numeric_preview}")
    except:
        pass

def main():
    print("=== FracPy Symbolic Computation Engine ===")
    
    # Example 1: Simple Polynomial (Kinematics)
    # x(t) = t^2 -> Used in fractional mechanics
    demo_computation(
        expr_str="t**2", 
        alpha=0.5, 
        description="Polynomial Function (Half-Derivative)"
    )

    # Example 2: Exponential Growth (Population Dynamics)
    # N(t) = e^(2t)
    demo_computation(
        expr_str="exp(2*t)", 
        alpha=0.5, 
        description="Exponential Function"
    )

    # Example 3: Composite/Linear Function
    # f(t) = 3t + 5
    # Demonstrates linearity property D(af + bg) = aD(f) + bD(g)
    demo_computation(
        expr_str="3*t + 5", 
        alpha=0.5, 
        description="Linear Combination"
    )

    print("\n=== Demo Completed ===")

if __name__ == "__main__":
    main()