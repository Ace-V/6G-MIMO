"""
check_setup.py – Verify that all dependencies are installed and print versions.

This is the first script to run after setting up the project.
It confirms the exact Qiskit / qiskit-algorithms API surface we rely on.
"""

import sys

def main():
    print(f"Python  : {sys.version}")

    import numpy as np
    print(f"NumPy   : {np.__version__}")

    import scipy
    print(f"SciPy   : {scipy.__version__}")

    import matplotlib
    print(f"Matplotlib: {matplotlib.__version__}")

    import qiskit
    print(f"Qiskit  : {qiskit.__version__}")

    import qiskit_algorithms
    print(f"qiskit-algorithms: {qiskit_algorithms.__version__}")

    # ---- Confirm the V2 primitives API we will use throughout the project ----
    from qiskit.primitives import StatevectorSampler          # V2 local sampler
    from qiskit_algorithms import QAOA                        # QAOA solver
    from qiskit_algorithms.optimizers import COBYLA            # classical optimizer
    from qiskit.quantum_info import SparsePauliOp              # Hamiltonian builder

    print("\n[OK] All imports OK -- project is ready to use.")
    print("  Sampler class : qiskit.primitives.StatevectorSampler  (V2)")
    print("  QAOA class    : qiskit_algorithms.QAOA")

if __name__ == "__main__":
    main()
