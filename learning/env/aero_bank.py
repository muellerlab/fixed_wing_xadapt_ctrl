"""Aero bank from AVLAnalysisTools/dr_batch.py (env_bank_config.toml): one row per randomized Strix geometry.

    aero / aero_names    GeneralCode AerodynamicCoefficients fields in the sim frame; array fields are split
                         out as name[i] (e.g. CL_delta_aileron[0])
    wing / wing_names    WingParams (the same for every row: the geometry outline is not randomized)
    params / param_names dihedral, wing_camber, wing_camber_pos, washout, airspeed (the trim airspeed AVL
                         linearized about) [m/s]
"""
import os

import numpy as np

DEFAULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "aero_banks", "strix.npz")


class AeroBank:
    def __init__(self, path=DEFAULT_PATH):
        data = np.load(path)
        self.path = path
        self.aero = data["aero"]
        self.aero_names = [str(n) for n in data["aero_names"]]
        self.params = data["params"]
        self.param_names = [str(n) for n in data["param_names"]]
        # columns that differ between rows (the ones that are exactly constant, e.g. zero cross terms, do not)
        self.varying = np.flatnonzero(self.aero.max(axis=0) > self.aero.min(axis=0))
        self.varying_names = [self.aero_names[i] for i in self.varying]

    def __len__(self):
        return self.aero.shape[0]

    def param(self, i, name):
        return float(self.params[i, self.param_names.index(name)])

    def airspeed(self, i):
        """Trim airspeed [m/s] row i was linearized about."""
        return self.param(i, "airspeed")

    def apply_row(self, coeffs, i):
        """Write row i's coefficients into an AerodynamicCoefficients (in place; returns it). Coefficients the
        bank does not hold keep their values. Array fields are read, changed and written back whole: an
        element assigned into the list pybind returns would not reach the C++ struct."""
        arrays = {}
        for name, value in zip(self.aero_names, self.aero[i]):
            if "[" in name:
                base, index = name[:-1].split("[")
                if base not in arrays:
                    arrays[base] = list(getattr(coeffs, base))
                arrays[base][int(index)] = float(value)
            else:
                setattr(coeffs, name, float(value))
        for base, values in arrays.items():
            setattr(coeffs, base, values)
        return coeffs

    def varying_values(self, coeffs):
        """The bank's varying coefficients (varying_names order) read from an AerodynamicCoefficients, e.g. the
        nominal ones; for a bank row this equals self.aero[i, self.varying]."""
        values = []
        for name in self.varying_names:
            if "[" in name:
                base, index = name[:-1].split("[")
                values.append(float(list(getattr(coeffs, base))[int(index)]))
            else:
                values.append(float(getattr(coeffs, name)))
        return np.array(values)

    def describe(self, i):
        return ", ".join("{} {:.4g}".format(n, v) for n, v in zip(self.param_names, self.params[i]))
