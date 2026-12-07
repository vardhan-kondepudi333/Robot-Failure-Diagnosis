import numpy as np
import pandas as pd

class PhysicalSeverityIndex:
    """
    Experimental Abnormality Severity Index (ASI / PSI) for Robotic Contact Failures.
    
    Combines:
    1. Peak 3D resultant force magnitude (mechanical shock peak)
    2. Cumulative force energy proxy (sustained impact work)
    3. Peak 3D resultant torque magnitude (rotational binding stress)
    Normalized against empirical nominal baseline values.
    """
    def __init__(self, f_base=60.0, e_base=50000.0, t_base=15.0, weights=(0.4, 0.3, 0.3)):
        self.f_base = f_base
        self.e_base = e_base
        self.t_base = t_base
        self.w1, self.w2, self.w3 = weights
        
    def compute_severity(self, matrix_15x6):
        """
        Computes continuous PSI and categorizes into descriptive abnormality tiers.
        """
        mat = np.asarray(matrix_15x6, dtype=np.float64)
        Fx, Fy, Fz = mat[:, 0], mat[:, 1], mat[:, 2]
        Tx, Ty, Tz = mat[:, 3], mat[:, 4], mat[:, 5]
        
        F_res = np.sqrt(Fx**2 + Fy**2 + Fz**2)
        T_res = np.sqrt(Tx**2 + Ty**2 + Tz**2)
        
        f_max = float(np.max(F_res))
        f_energy = float(np.sum(F_res**2))
        t_max = float(np.max(T_res))
        
        # Normalized continuous index
        psi_score = (
            self.w1 * (f_max / self.f_base) +
            self.w2 * (f_energy / self.e_base) +
            self.w3 * (t_max / self.t_base)
        )
        
        # Categorize into descriptive abnormality tiers
        if psi_score <= 1.2:
            tier = "Tier 0: Nominal Execution"
        elif psi_score <= 2.5:
            tier = "Tier 1: Low Abnormality (Minor Contact Friction)"
        elif psi_score <= 5.0:
            tier = "Tier 2: Moderate Abnormality (Binding / Displacement)"
        else:
            tier = "Tier 3: High Abnormality (Severe Impact / Catastrophic Collision)"
            
        return {
            'psi_score': round(psi_score, 4),
            'severity_tier': tier,
            'peak_force': round(f_max, 2),
            'force_energy': round(f_energy, 2),
            'peak_torque': round(t_max, 2)
        }

    def compute_dataset_severity(self, matrices_nx15x6):
        results = [self.compute_severity(m) for m in matrices_nx15x6]
        return pd.DataFrame(results)


class ExperimentalAbnormalitySeverityIndex:
    """Experimental abnormality severity index computed from uncalibrated sensor counts.

    The score keeps the original PSI formula for traceability. It is dimensionless and
    has no calibration against physical damage, so it must not be read as force, energy,
    damage or remaining life. Interpretation is relative to a task's normal records.
    """

    NAME = 'Experimental Abnormality Severity Index'

    def __init__(self, f_base=60.0, e_base=50000.0, t_base=15.0, weights=(0.4, 0.3, 0.3)):
        self.f_base, self.e_base, self.t_base = f_base, e_base, t_base
        self.weights = tuple(weights)

    def components(self, matrices):
        """Return weighted peak-force, squared-force and peak-torque terms for (N, 15, 6) input."""
        m = np.asarray(matrices, dtype=np.float64)
        if m.ndim == 2:
            m = m[None, ...]
        if m.ndim != 3 or m.shape[1:] != (15, 6):
            raise ValueError(f'Expected shape (N, 15, 6), got {m.shape}.')
        if not np.isfinite(m).all():
            raise ValueError('Sensor matrix contains NaN or infinite values.')
        f_res = np.sqrt((m[:, :, :3] ** 2).sum(axis=2))
        t_res = np.sqrt((m[:, :, 3:] ** 2).sum(axis=2))
        return pd.DataFrame({
            'peak_force_counts': f_res.max(axis=1),
            'sum_squared_force_counts2': (f_res ** 2).sum(axis=1),
            'peak_torque_counts': t_res.max(axis=1),
            'force_term': self.weights[0] * f_res.max(axis=1) / self.f_base,
            'squared_force_term': self.weights[1] * (f_res ** 2).sum(axis=1) / self.e_base,
            'torque_term': self.weights[2] * t_res.max(axis=1) / self.t_base,
        })

    def score(self, matrices):
        """Return the dimensionless index for (N, 15, 6) sensor windows."""
        c = self.components(matrices)
        return (c['force_term'] + c['squared_force_term'] + c['torque_term']).to_numpy()

    @staticmethod
    def reference_percentile(value, normal_scores):
        """Percentage of a task's normal reference scores at or below ``value``."""
        reference = np.asarray(normal_scores, dtype=np.float64)
        if reference.size == 0:
            raise ValueError('A non-empty normal reference is required.')
        return float(100.0 * np.mean(reference <= value))

    @staticmethod
    def describe(value, normal_scores):
        """Describe a score relative to the normal reference, without damage claims."""
        reference = np.asarray(normal_scores, dtype=np.float64)
        q95, maximum = np.quantile(reference, 0.95), reference.max()
        if value <= q95:
            return 'Within normal reference range'
        if value <= maximum:
            return 'Upper tail of normal reference range'
        return 'Above all normal reference records'
