"""One-port VNA correction and independent termination checks."""

from dataclasses import dataclass
import math

import numpy as np

from .native import InputError, complex_parts, float_value, int_value


@dataclass(frozen=True)
class ReferenceRead:
    label: str
    expected: complex
    raw: complex
    sigma: float
    count: int
    held: bool

    def public(self):
        return {"termination":self.label,"certified_gamma":complex_parts(self.expected),
                "measured_receiver":complex_parts(self.raw),"measured_component_sigma":self.sigma,
                "observed_repeats":self.count,"independent_witness":self.held}


@dataclass(frozen=True)
class Port:
    direction: complex
    source_match: complex
    tracking: complex
    coefficient_cov: np.ndarray
    condition_number: float
    reference_rms: float
    training: tuple[ReferenceRead,...]
    witnesses: tuple[ReferenceRead,...]

    def correct(self, raw):
        reflected = raw-self.direction
        operator = self.tracking+self.source_match*reflected
        valid = np.isfinite(operator) & (np.abs(operator)>1e-9)
        result = np.divide(reflected,operator,out=np.full(np.shape(raw),np.nan+1j*np.nan),where=valid)
        return result,valid

    def project(self, gamma):
        denominator = 1-self.source_match*gamma
        return self.direction+self.tracking*gamma/denominator

    def radio_derivative(self, measured):
        difference = measured-self.direction
        operator = self.tracking+self.source_match*difference
        return self.tracking/operator**2

    def corrected_sigma(self, measured, receiver_sigma):
        spread = np.abs(self.radio_derivative(measured))*receiver_sigma
        predicted, usable = self.correct(measured)
        # A relative fit residual represents remaining transfer uncertainty.
        propagated = self.reference_rms*(1.+np.abs(predicted))
        return np.where(usable,np.hypot(spread,propagated),np.nan)

    def witness_rows(self, limit):
        values = []
        for reference in self.witnesses:
            estimated, usable = self.correct(reference.raw)
            measured = complex(estimated) if bool(usable) else None
            if measured is None:
                residual = None
            else:
                residual = float(abs(measured-reference.expected))
            supported = residual is not None and residual<=limit
            values.append(reference.public()|{"corrected_gamma":complex_parts(measured) if measured is not None else None,
                          "absolute_gamma_error":residual,"within_declared_witness_limit":supported})
        return values

    def public(self, limit):
        training = [read.public() for read in self.training]
        holdout = self.witness_rows(limit)
        return {"directivity":complex_parts(self.direction),"source_match":complex_parts(self.source_match),
                "reflection_tracking":complex_parts(self.tracking),"reference_matrix_condition":self.condition_number,
                "receiver_training_rms":self.reference_rms,"term_covariance_real_trace":float(np.trace(self.coefficient_cov).real),
                "training_references":training,"independent_terminals":holdout,"witness_absolute_limit":limit,
                "reference_plane_witnessed":bool(holdout) and all(row["within_declared_witness_limit"] for row in holdout)}


def well_formed_samples(samples, support, minimum):
    usable = samples[support]
    if len(usable)<minimum:
        return None
    # Median components give a robust location without treating amplitude as signed.
    centre = np.median(usable.real)+1j*np.median(usable.imag)
    spread = max(float(1.4826*np.median(np.abs(usable-centre)))/math.sqrt(2.),1e-8)
    return complex(centre),spread,len(usable)


def observations(capture, frequency, options):
    known = capture.array("standard_known")[frequency]
    readings = capture.array("standard_raw")[frequency]
    support = capture.array("standard_support")[frequency]
    count = int_value(options.get("minimum_termination_reads",3),"Minimum repeated terminal reads",2,readings.shape[-1])
    available = []
    for index, (target, trace, observed) in enumerate(zip(known,readings,support)):
        computed = well_formed_samples(trace,observed,count)
        if computed is None:
            continue
        measured, spread, n = computed
        sigma = max(spread,capture.standards.sigma)/math.sqrt(n)
        available.append(ReferenceRead(capture.standards.names[index],complex(target),measured,sigma,n,
                                       index in capture.standards.held))
    return tuple(available)


def _weighted_fit(measured, certified, sigmas):
    design = np.column_stack([np.ones(len(measured)),certified,measured*certified])
    robust = np.ones(len(sigmas))
    for _ in range(4):
        effective = np.sqrt(robust)/sigmas
        matrix = design*effective[:,None]
        _, values, _ = np.linalg.svd(matrix,full_matrices=False)
        if values[-1]<=values[0]*1e-7:
            raise InputError("Observed terminations do not span the three complex error terms.")
        terms = np.linalg.lstsq(matrix,measured*effective,rcond=1e-7)[0]
        deviations = np.abs(design@terms-measured)/sigmas
        robust = np.minimum(1.,2.2/np.maximum(deviations,1e-7))
    condition = float(values[0]/values[-1])
    covariance = np.linalg.pinv(matrix.conj().T@matrix)
    return terms,condition,covariance


def fit(capture, frequency, options):
    values = observations(capture,frequency,options)
    training = tuple(v for v in values if not v.held)
    witnesses = tuple(v for v in values if v.held)
    if len(training)<3:
        raise InputError("A one-port fit needs three independently observed training terminations.")
    measured = np.array([std.raw for std in training])
    certified = np.array([std.expected for std in training])
    sigma = np.array([std.sigma for std in training])
    beta,condition,covariance = _weighted_fit(measured,certified,sigma)
    direct, combined, match = beta
    tracking = combined+direct*match
    if abs(match)>=.98 or abs(tracking)<.02:
        raise InputError("The estimated one-port tracking is outside the supported physical interval.")
    expected = direct+tracking*certified/(1-match*certified)
    error = float(np.sqrt(np.mean(np.abs(expected-measured)**2)))
    return Port(direct,match,tracking,covariance,condition,error,training,witnesses)


def witness_limit(options):
    return float_value(options.get("maximum_reference_error",.0012),"Maximum independent reflection error",1e-7,.3)


def require_witness(capture, model, options):
    rows = model.witness_rows(witness_limit(options))
    if (len(rows)!=len(capture.standards.held)
            or not all(row["within_declared_witness_limit"] for row in rows)):
        raise InputError("This frequency lacks passing independent terminal evidence at the declared reference plane.")
    return rows


def admittance(gamma, impedance):
    near = 1+gamma
    valid = np.isfinite(near)&(np.abs(near)>1e-5)
    values = np.divide(1-gamma,impedance*near,out=np.full(np.shape(gamma),np.nan+1j*np.nan),where=valid)
    return values,valid


def admittance_sigma(gamma, gamma_sigma, impedance):
    return 2*gamma_sigma/(impedance*np.maximum(np.abs(1+gamma),1e-8)**2)


def calibration_cross_checks(capture, frequency, options):
    refs = observations(capture,frequency,options)
    training = [ref for ref in refs if not ref.held]
    if len(training)<4:
        raise InputError("Leaving out a fitting terminal needs at least four supported measured standards.")
    rows = []
    for excluded in training:
        used = [ref for ref in training if ref.label!=excluded.label]
        observed = np.array([ref.raw for ref in used])
        known = np.array([ref.expected for ref in used])
        sigma = np.array([ref.sigma for ref in used])
        fit_terms,condition,covariance = _weighted_fit(observed,known,sigma)
        direct,combined,match = fit_terms
        trial = Port(direct,match,combined+direct*match,covariance,condition,0.,tuple(used),(excluded,))
        measured = trial.witness_rows(witness_limit(options))[0]
        rows.append(measured|{"reused_training":[ref.label for ref in used],"condition":condition})
    return rows
