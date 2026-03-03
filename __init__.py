import os
import time
import sys

import numpy as np

from typing import List, Optional

from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[4]))

from base.nc import NCBaseEnvironment

from .utils import k_taper, k_profile_to_segments_2


class Environment(NCBaseEnvironment):
    
    name = "lcls_taper_cu_hxr"

    N = 32     # number of undulator in cu_hxr
    K0 = 2.55     # K value at begining of undulator
    KACT = [f"Kact_{i:02d}" for i in range(1, N + 1)]
    DSKACT = [f"DSKact_{i:02d}" for i in range(1, N + 1)]

    variables = {
        "a": [0.02, 0.06],
        "split_ix": [0, 0],
        "powr": [1.9, 2.1],
    }

    observables = [
        "energy",
        "beamrate",
        "pulse_id",
        "pulse_intensity_mean",
        "pulse_intensity_std_relative",
        "k_profile",
        "k_profile_min",
        "k_profile_max",
        "Kact",
        "DSKact",
    ] + KACT + DSKACT

    def __init__(self, interface = None, params = None):
        super().__init__(interface, params)

        p = dict(params) if isinstance(params,dict) else {}
        p.setdefault("k0", self.K0)      
        p["n"] = 2 * self.N     # number of undulator x2
        self._params = p
    
        self.variables = dict(self.variables)
        self.variables["split_ix"] = [int(0.25 * p["n"]), int(0.75 * p["n"])]
        split0 = int(self.variables["split_ix"][0])
        self._vars = {
            "a": 0.02,
            "split_ix": split0,
            "powr": 2.0,
        }
        self._obs = {
            "energy": None,
            "beamrate": None,
            "pulse_id": None,
            "pulse_intensity_mean": None,
            "pulse_intensity_std_relative": None,
            "k_profile": None,
            "k_profile_min": None,
            "k_profile_max": None,
            "Kact": None, 
            "DSKact": None,
            **{key: None for key in self.KACT},
            **{key: None for key in self.DSKACT},
            }
        self._modified = True

    readonly: bool = False  # set to True if do not want to change the machine state
    energy_pv: str = "BEND:DMPH:400:BDES"     # HXR electron energy
    beamrate_pv: str = "EVNT:SYS0:1:LCLSBEAMRATE"     # LCLSBEAM Event Rate
    pulse_id_pv: str = "PATT:SYS0:1:PULSEID"     # pulse ID
    pulse_intensity_pv: str = "GDET:FEE1:361:ENRCHSTCUHBR"     # gas detector pv

    def get_variables(self, variable_names):
        value = self._vars
        return {key: value[key] for key in variable_names}
    
    def set_variables(self, variable_inputs):
        value = self._vars
        changed = False
        for key, val in variable_inputs.items():
            if key == "split_ix":
                val = int(val)
            else:
                val = float(val)
            if value.get(key) != val:
                value[key] = val
                changed = True
        if changed:
            object.__setattr__(self, "_modified", True)
    
    def get_observables(self, observable_names: List[str]):
        p = getattr(self, "_params", {})
        v = getattr(self, "_vars", {})
        
        # Calculate taper profile
        kp = k_taper(k0=float(p["k0"]),
                     a=float(v["a"]),
                     n=int(p["n"]),
                     split_ix=int(v["split_ix"]),
                     powr=float(v["powr"]),
                     )
        self._k_profile = np.asarray(kp, dtype=float)
        
        # Calculate taper profile
        kact, dskact = k_profile_to_segments_2(self._k_profile, n_segments=int(self.N))
        self._kact = np.asarray(kact, dtype=float)
        self._dskact = np.asarray(dskact, dtype=float)
        
        mapping = {
            "pulse_intensity_mean": f"mean(`{self.pulse_intensity_pv}`)",
            "pulse_intensity_std_relative": (f"std(`{self.pulse_intensity_pv}`) / mean(`{self.pulse_intensity_pv}`)"),
         }
        reverse_mapping = {value: key for key, value in mapping.items()}

        taper_names = {"k_profile", "k_profile_min", "k_profile_max", "Kact", "DSKact",
                       *self.KACT, *self.DSKACT
                       }
        new_observable_names = []
        for name in observable_names:
            if name in taper_names:
                continue
            if name in mapping:
                new_observable_names += [mapping[name]]
            else:
                new_observable_names += [name]
        results = super().get_observables(new_observable_names)

        out = {}
        for name, val in results.items():
            if name in reverse_mapping:
                out[reverse_mapping[name]] = val
            else:
                out[name] = val

        if "k_profile" in observable_names:
            out["k_profile"] = kp.tolist()
        if "k_profile_min" in observable_names:
            out["k_profile_min"] = float(np.min(kp.tolist()))
        if "k_profile_max" in observable_names:
            out["k_profile_max"] = float(np.max(kp.tolist()))
        if "Kact" in observable_names:
            out["Kact"] = self._kact.tolist()
        if "DSKact" in observable_names:
            out["DSKact"] = self._dskact.tolist()
        
        for i in range(self.N):
            out[f"Kact_{i+1:02d}"] = float(self._kact[i])
            out[f"DSKact_{i+1:02d}"] = float(self._dskact[i])

        return out