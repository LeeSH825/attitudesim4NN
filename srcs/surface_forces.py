"""Compatibility import for dynamics.surface_forces."""

if __package__:
    from .dynamics.surface_forces import install_surface_forces
else:
    from dynamics.surface_forces import install_surface_forces

__all__ = ["install_surface_forces"]
