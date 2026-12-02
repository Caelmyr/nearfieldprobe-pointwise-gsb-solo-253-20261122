"""Calibrate the probe's geometrical coupling from measured approach standards."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .calibration import admittance, admittance_sigma
from .native import InputError, complex_parts, float_value, int_value


def _factors(gap, scale, length):
    distance = gap/length
    return scale/(1.+distance**2)


def _prediction(gap, target, parameter):
    return parameter[0]+1j*parameter[1]+_factors(gap,parameter[2],parameter[3])*target


@dataclass(frozen=True)
class Approach:
    stray_si: complex
    scale: float
    decay_um: float
    bracket_um: tuple[float,float]
    parameter_covariance: np.ndarray
    rms_uS: float
    supported_fit_points: int
    independent: tuple[dict,...]
    residuals: tuple[dict,...]

    def factor(self, gap):
        return _factors(gap,self.scale,self.decay_um)

    def gradient(self, gap):
        step = gap/self.decay_um
        return -2*self.scale*step/(self.decay_um*(1.+step**2)**2)

    def lift_sensitivity(self, gap, local_value):
        return np.abs(self.gradient(gap)*local_value)

    def supported(self, gap):
        lower,upper = self.bracket_um
        return np.isfinite(gap)&(gap>=lower)&(gap<=upper)

    def recover_si(self, wave, gap):
        scale = self.factor(gap)
        return (wave-self.stray_si)/np.maximum(scale,.000001)

    def public(self):
        return {"stray_admittance_uS":complex_parts(self.stray_si*1e6),"tip_scale":self.scale,
                "coupling_decay_um":self.decay_um,"physical_gap_range_um":list(self.bracket_um),
                "parameter_standard_errors":np.sqrt(np.maximum(np.diag(self.parameter_covariance),0)).tolist(),
                "fit_training_points":self.supported_fit_points,"fit_rms_uS":self.rms_uS,
                "withheld_gap_checks":list(self.independent),"reference_residuals":list(self.residuals)}


def _measured_reference(capture, frequency, calibration):
    raw = capture.array("coupling_raw")[frequency]
    gamma, available = calibration.correct(raw)
    measured, usable = admittance(gamma,capture.info["impedance_ohm"])
    support = available&usable&capture.array("coupling_support")[frequency]
    sigmas = calibration.corrected_sigma(raw,capture.standards.sigma)
    precision = np.maximum(1e-8,admittance_sigma(gamma,sigmas,capture.info["impedance_ohm"]))
    known = capture.array("coupling_known")[frequency]
    gaps = capture.array("coupling_gap_um")
    return measured,known[:,None],gaps[None,:],support,precision


def _select_independent(gaps, support, options):
    total = gaps.shape[1]
    held = int_value(options.get("withheld_gap_index",total//2),"Withheld physical gap index",1,total-2)
    coverage = support.copy()
    coverage[:,held] = False
    if np.count_nonzero(np.any(coverage,axis=0))<3 or np.count_nonzero(np.any(coverage,axis=1))<2:
        raise InputError("The measured approach needs at least three training gaps and two material references.")
    independent = support & (np.arange(total)==held)
    return coverage,independent


def _spread(jacobian, residual, nterms):
    weighting = jacobian.T@jacobian
    return np.linalg.pinv(weighting)*float(residual@residual)/max(len(residual)-nterms,1)


def fit(capture, frequency, calibration, options):
    received, target, gap, supported, sigma = _measured_reference(capture,frequency,calibration)
    use,independent = _select_independent(gap,supported,options)
    gap_values = np.broadcast_to(gap,received.shape)
    target_values = np.broadcast_to(target,received.shape)
    measured_uS = received*1e6
    target_uS = target_values*1e6
    uncertainty_uS = sigma*1e6

    def error(params):
        predicted = _prediction(gap_values[use],target_uS[use],params)
        diff = (predicted-measured_uS[use])/uncertainty_uS[use]
        return np.r_[diff.real,diff.imag]

    strays = measured_uS[:, -1][supported[:, -1]]
    start = np.mean(strays) if len(strays) else np.mean(measured_uS[use])
    initial = [float(start.real),float(start.imag),.7,.65]
    result = least_squares(error,initial,bounds=([-1e6,-1e6,.002,.007],[1e6,1e6,4.,30.]),
                           loss="soft_l1",f_scale=1.5,max_nfev=140,x_scale="jac")
    if not result.success or np.linalg.matrix_rank(result.jac)!=4:
        raise InputError("These approach observations leave probe coupling or stray load unresolved.")
    estimated = _prediction(gap_values,target_uS,result.x)
    residual = estimated-measured_uS
    training_rms = float(np.sqrt(np.mean(np.abs(residual[use])**2)))
    tolerance = float_value(options.get("maximum_approach_error_uS",5.),"Independent approach tolerance in µS",.03,2000.)
    witnesses = []
    residuals = []
    for material,position in np.argwhere(supported):
        row = {"material_index":int(material),"gap_um":float(gap_values[material,position]),
               "correction_error_uS":float(abs(residual[material,position])),
               "uncertainty_uS":float(uncertainty_uS[material,position])}
        if independent[material,position]:
            witnesses.append(row|{"passes":row["correction_error_uS"]<=tolerance})
        else:
            residuals.append(row)
    if not witnesses or not all(row["passes"] for row in witnesses):
        raise InputError("The independent approach control fails at the selected gap.")
    observed_gaps = gap_values[use]
    param = result.x
    return Approach(complex(param[0],param[1])*1e-6,float(param[2]),float(param[3]),
                    (float(observed_gaps.min()),float(observed_gaps.max())),
                    _spread(result.jac,result.fun,4),training_rms,int(use.sum()),tuple(witnesses),tuple(residuals))


def gap_envelope(capture, options):
    floor = float_value(options.get("minimum_gap_um",.075),"Smallest proved original gap",0.,10000.)
    ceiling = float_value(options.get("maximum_gap_um",2.45),"Largest proved original gap",floor,10000.)
    height = capture.array("height")
    lift = capture.array("lift")
    present = capture.array("height_support")
    rough_distance = lift-height
    valid = present[None,:,:]&(rough_distance>=floor)&(rough_distance<=ceiling)
    overlap = np.sum(valid,axis=0)
    with np.errstate(divide="ignore",invalid="ignore"):
        lower = np.min(np.where(valid,rough_distance,np.inf),axis=0)
        upper = np.max(np.where(valid,rough_distance,-np.inf),axis=0)
    lower = np.where(overlap>0,lower,np.nan)
    upper = np.where(overlap>0,upper,np.nan)
    return rough_distance,valid,lower,upper,overlap


def independent_gap_checks(capture, gap, measured, options):
    allowance = float_value(options.get("maximum_nominal_gap_error_um",.12),"Distance tolerance from nominal in µm",.001,5.)
    nominal = capture.array("sweep_height")
    rows = []
    for index in range(capture.count):
        support = measured[index]
        observed = gap[index][support]
        if len(observed):
            delta = observed-nominal[index]
            within = np.abs(delta)<=allowance
            row = {"actual_gap_um":[float(np.min(observed)),float(np.max(observed))],
                   "observed_median_gap_um":float(np.median(observed)),
                   "relative_p95_um":float(np.quantile(np.abs(delta),.95)),
                   "outside_nominal_tolerance":int((~within).sum())}
        else:
            row = {"actual_gap_um":None,"observed_median_gap_um":None,"relative_p95_um":None,
                   "outside_nominal_tolerance":None}
        rows.append(row|{"sweep":capture.sweeps[index],"direction":capture.info["scan_direction"][index],
                         "nominal_gap_um":float(nominal[index]),"qualified_original_cells":int(np.count_nonzero(support))})
    return rows
