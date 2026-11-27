"""Spacecraft inertia about its center of mass, expressed in body axes."""

import numpy as np


def inertia_tensor(vehicle, mass):
    if vehicle["inertia_kg_m2"] is not None:
        inertia = np.asarray(vehicle["inertia_kg_m2"], dtype=float)
        if (inertia.shape != (3, 3) or not np.isfinite(inertia).all()
                or not np.allclose(inertia, inertia.T, rtol=1e-10, atol=1e-14)):
            raise ValueError("inertia_kg_m2 must be a finite symmetric 3 by 3 tensor")
        inertia = (inertia + inertia.T) / 2
        moments = np.linalg.eigvalsh(inertia)
        if moments[0] <= 0 or moments[2] > (moments[0] + moments[1]) * (1 + 1e-10):
            raise ValueError("Principal moments must be positive and satisfy the triangle inequality")
        return inertia
    if vehicle.get("uniform_box_m") is None:
        raise ValueError("Spacecraft inertia is unknown. Supply inertia_kg_m2 or the three uniform_box_m lengths.")
    sides = np.asarray(vehicle["uniform_box_m"], dtype=float)
    if sides.shape != (3,) or not np.all(np.isfinite(sides) & (sides > 0)):
        raise ValueError("uniform_box_m must contain three finite positive lengths")
    x2, y2, z2 = sides**2
    return (mass / 12) * np.diag([y2 + z2, z2 + x2, x2 + y2])
