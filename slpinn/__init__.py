"""SL-PINN: semi-Lagrangian physics-informed neural networks.

The inverse characteristic flow map Psi_theta(t, z) -> z0 of a transport
equation is learned on the characteristic residual, and the solution is
reconstructed as f = f0(Psi_theta), with the sources integrated along the
learned characteristics.
"""

__version__ = "1.0.0"
