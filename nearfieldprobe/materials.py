"""Native-grid retrieval of local complex admittance from multiple known gaps."""

from dataclasses import dataclass
import numpy as np

from . import approach, calibration
from .native import InputError, float_value, int_value


@dataclass(frozen=True)
class ScanStack:
    capture: object
    frequency_index: int
    port: object
    tip: object
    gamma: np.ndarray
    converted: np.ndarray
    valid: np.ndarray
    gap_um: np.ndarray
    factor: np.ndarray
    uncertainty: np.ndarray

    @property
    def frequency(self):
        return self.capture.frequencies[self.frequency_index]

    def with_region(self, mask):
        return self.valid & mask[None,:,:]


@dataclass(frozen=True)
class Material:
    original: ScanStack
    estimated_si: np.ndarray
    sigma_si: np.ndarray
    support: np.ndarray
    physical_passive: np.ndarray
    count: np.ndarray
    residual_us: np.ndarray
    prediction: np.ndarray
    precision_weight: np.ndarray
    consistency: np.ndarray

    @property
    def conductance_us(self):
        return self.estimated_si.real*1e6

    @property
    def capacitance_ff(self):
        return self.estimated_si.imag*1e6/(2*np.pi*self.original.frequency)

    @property
    def sigma_us(self):
        return self.sigma_si*1e6

    @property
    def sigma_ff(self):
        return self.sigma_us/(2*np.pi*self.original.frequency)

    def public(self, region):
        included = self.support&region
        valid = included&self.physical_passive&self.consistency

        def median(values, mask):
            return float(np.median(values[mask])) if np.any(mask) else None

        return {"source_frequency_ghz":self.original.frequency,
                "geometrically_observed_cells":int(included.sum()),
                "passive_consistent_cells":int(valid.sum()),
                "negative_conductance_with_uncertainty_cells":int(np.sum(included&~self.physical_passive)),
                "inconsistent_observed_lifts":int(np.sum(included&~self.consistency)),
                "conductance_median_uS":median(self.conductance_us,valid),
                "capacitance_median_fF":median(self.capacitance_ff,valid),
                "conditional_component_sigma_median_uS":median(self.sigma_us,valid),
                "fit_residual_median_uS":median(self.residual_us,included),
                "probe_geometry":self.original.tip.public(),
                "fit_basis":"Real and imaginary SI admittance share the same measured approach factor. The reported uncertainty is conditional on the calibrated model."}


def open_stack(capture, options, *, frequency=None):
    index = capture.frequency(options.get("frequency_ghz") if frequency is None else frequency)
    model = calibration.fit(capture,index,options)
    calibration.require_witness(capture,model,options)
    tip = approach.fit(capture,index,model,options)
    raw = capture.array("raw")[index]
    support = capture.array("support")[index]
    height = capture.array("height")
    stage = capture.array("lift")
    gap = stage-height[None,:,:]
    gamma, directed = model.correct(raw)
    detected = support&(np.abs(raw)<capture.info["noise_floor_adu"])
    loaded, converted = calibration.admittance(gamma,capture.info["impedance_ohm"])
    valid = directed & converted & detected & tip.supported(gap) & capture.array("height_support")[None,:,:]
    g_sigma = model.corrected_sigma(raw,capture.standards.sigma)
    sigma = calibration.admittance_sigma(gamma,g_sigma,capture.info["impedance_ohm"])
    # Common model error can affect every sweep; keep a separate floor in final estimate.
    height_error = float_value(options.get("surface_height_sigma_um",.005),"Surface height uncertainty in µm",.00001,20.)
    constant = tip.recover_si(loaded,gap)
    motion = height_error*tip.lift_sensitivity(gap,constant)
    sigma = np.maximum(np.hypot(sigma,motion),1e-9)
    return ScanStack(capture,index,model,tip,gamma,loaded,valid,gap,tip.factor(gap),sigma)


def _fit_stack(stack, options, omit, prior_usable):
    measured = stack.valid.copy()
    if omit is not None:
        measured[omit] = False
    if prior_usable is not None:
        measured &= prior_usable
    density = int_value(options.get("minimum_lifts",2),"Required measured approaches",1,stack.capture.count)
    inverse_variance = np.where(measured,1./stack.uncertainty**2,0.)
    predictor = stack.factor
    shifted = stack.converted-stack.tip.stray_si
    weighted = np.sum(np.where(measured,inverse_variance*predictor*shifted,0.),axis=0)
    power = np.sum(inverse_variance*predictor**2,axis=0)
    estimate = np.divide(weighted,power,out=np.full(power.shape,np.nan+1j*np.nan),where=power>0)
    n = measured.sum(axis=0)
    prediction = stack.tip.stray_si+predictor*estimate
    error = prediction-stack.converted
    mean_squared = np.divide(np.sum(np.where(measured,np.abs(error)**2,0.),axis=0),n,
                             out=np.full(power.shape,np.nan),where=n>0)
    noise = np.sqrt(np.divide(1.,power,out=np.full(power.shape,np.nan),where=power>0))
    shared = np.sqrt(np.maximum(stack.tip.parameter_covariance[0,0],stack.tip.parameter_covariance[1,1]))*1e-6
    conditional = np.hypot(noise,shared)
    residual = 1e6*np.sqrt(mean_squared)
    floor = float_value(options.get("minimum_factor",.04),"Minimum summed coupling evidence",.001,10.)
    confidence = (n>=density)&(np.sqrt(np.sum(np.where(measured,predictor**2,0.),axis=0))>=floor)&np.isfinite(conditional)
    physical = estimate.real+2*conditional>=0.
    threshold = float_value(options.get("maximum_lift_residual_uS",9.),"Maximum observed lift disagreement in µS",.02,10000.)
    return Material(stack,estimate,conditional,confidence,physical,n,residual,prediction,power,residual<=threshold)


def recover(capture, options, *, frequency=None, omit=None):
    stack = open_stack(capture,options,frequency=frequency)
    return _fit_stack(stack,options,omit,None)


def trace_lift(stack, column, row):
    kept = stack.valid[:,row,column]
    result = []
    for index in range(stack.capture.count):
        reading = stack.converted[index,row,column]
        gain = stack.factor[index,row,column]
        supported = bool(kept[index])
        result.append({"sweep":stack.capture.sweeps[index],"physical_gap_um":float(stack.gap_um[index,row,column]),
                       "measured_total_conductance_uS":float(reading.real*1e6) if supported else None,
                       "measured_total_susceptance_uS":float(reading.imag*1e6) if supported else None,
                       "physical_factor":float(gain),
                       "row_clock":stack.capture.clock(index,row),
                       "supported":supported})
    return result


def held_plane(capture, options):
    hold = capture.sweep(options.get("witness_sweep",min(2,capture.count-1)))
    if capture.count<3:
        raise InputError("Holding out a native sweep requires at least three separately recorded approaches.")
    estimate = recover(capture,options,omit=hold)
    stack = estimate.original
    appeared = stack.valid[hold]
    early = estimate.support&estimate.physical_passive&estimate.consistency
    shared = early&appeared
    predicted = estimate.prediction[hold]
    residual = predicted-stack.converted[hold]
    gap_tolerance = float_value(options.get("witness_error_uS",5.),"Independent sweep error in µS",.001,5000.)
    measured = 1e6*np.abs(residual)
    expected = np.hypot(estimate.sigma_si*stack.factor[hold],stack.uncertainty[hold])*1e6
    passed = shared & (measured<=gap_tolerance+2*expected)
    return estimate,hold,shared,passed,measured,expected
