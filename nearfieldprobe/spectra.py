"""Measured frequency sweeps and bounded comparison of material dispersion."""

from dataclasses import dataclass

import numpy as np

from . import materials
from .native import InputError, complex_parts, float_value, int_value


@dataclass(frozen=True)
class Spectrum:
    frequency_ghz: np.ndarray
    complex_uS: np.ndarray
    noise_uS: np.ndarray
    native: np.ndarray
    acquired: tuple[object,...]
    unavailable: tuple[dict,...]

    @property
    def angular(self):
        return 2*np.pi*self.frequency_ghz

    def observe(self, column, row):
        values = []
        for frequency,sweep,item,sigma,keep in zip(self.frequency_ghz,self.acquired,
                                                   self.complex_uS[:,row,column],self.noise_uS[:,row,column],
                                                   self.native[:,row,column]):
            values.append({"frequency_ghz":float(frequency),
                           "complex_admittance_uS":complex_parts(item) if keep else None,
                           "electrical_conductance_uS":float(item.real) if keep else None,
                           "effective_capacitance_fF":float(item.imag/(2*np.pi*frequency)) if keep else None,
                           "conditional_sigma_uS":float(sigma) if keep else None,
                           "raw_lifts":int(sweep.count[row,column]) if sweep is not None else 0,
                           "observed":bool(keep)})
        return values


def read(capture, options):
    acquired = []
    no_support = []
    for frequency in capture.frequencies:
        try:
            recovered = materials.recover(capture,options,frequency=frequency)
        except InputError as exc:
            acquired.append(None)
            no_support.append({"frequency_ghz":frequency,"reason":str(exc)})
        else:
            acquired.append(recovered)
    if sum(one is not None for one in acquired)<3:
        raise InputError("At least three recorded and independently calibrated frequencies are needed.")
    blank_complex = np.full(capture.shape,np.nan+1j*np.nan)
    blank_real = np.full(capture.shape,np.nan)
    blank_mask = np.zeros(capture.shape,dtype=bool)
    return Spectrum(np.asarray(capture.frequencies),
                    np.stack([one.estimated_si*1e6 if one else blank_complex for one in acquired]),
                    np.stack([one.sigma_us if one else blank_real for one in acquired]),
                    np.stack([one.support&one.physical_passive&one.consistency if one else blank_mask for one in acquired]),
                    tuple(acquired),tuple(no_support))


@dataclass(frozen=True)
class Network:
    params: np.ndarray
    tau_ns: np.ndarray
    fit_rms: np.ndarray
    prediction: np.ndarray
    predicted_covariance: np.ndarray
    physical: np.ndarray
    count: np.ndarray

    def quantity(self, name):
        if name=="g":
            return self.params[0]
        if name=="c":
            return self.params[1]
        return self.params[2]


@dataclass(frozen=True)
class Dispersion:
    observed: Spectrum
    ordinary: Network
    relaxation: Network
    held_index: int
    joint_support: np.ndarray
    ordinary_hold_error: np.ndarray
    relaxation_hold_error: np.ndarray
    better_on_hold: np.ndarray
    observed_loss_delta: np.ndarray
    observed_capacitance_delta: np.ndarray

    def public(self, region):
        keep = self.joint_support&region
        useful = self.better_on_hold&keep
        winner = self.relaxation.tau_ns[useful]
        return {"observed_frequencies_ghz":self.observed.frequency_ghz.tolist(),
                "frequency_support_missing":list(self.observed.unavailable),
                "independent_frequency_ghz":float(self.observed.frequency_ghz[self.held_index]),
                "held_frequency_joint_cells":int(keep.sum()),
                "relaxation_qualifies_distinct_prediction_cells":int(useful.sum()),
                "relaxation_best_supported_median_ns":float(np.median(winner)) if len(winner) else None,
                "plain_model":"Y = G + i·ω·C",
                "relaxation_model":"Y = G + i·ω·[C_inf + ΔC/(1 + i·ω·τ)]",
                "qualification":"Both fitted models exclude the plotted witness frequency. The alternative prediction must improve the actual withheld complex load and remain passive."}


def _model_rows(angular, tau=None):
    dc = np.ones_like(angular,dtype=complex)
    capacitance = 1j*angular
    terms = [dc,capacitance]
    if tau is not None:
        terms.append(capacitance/(1+1j*angular*tau))
    return np.column_stack(terms)


def _training_shapes(observations, held):
    planes = observations.native.copy()
    planes[held] = False
    return planes,planes.sum(axis=0)


def _signature_order(measured):
    vector = np.packbits(measured.T,axis=1)
    patterns, label = np.unique(vector,axis=0,return_inverse=True)
    for key in range(len(patterns)):
        indices = np.flatnonzero(label==key)
        use = measured[:,indices[0]]
        if use.any():
            yield indices,use


def _separate(matrix, values):
    return np.concatenate((matrix.real,matrix.imag),axis=0),np.concatenate((values.real,values.imag),axis=0)


def _linear_subsets(basis_terms, observed_terms, measured):
    basis, values = _separate(basis_terms[measured],observed_terms[measured])
    terms = basis.shape[1]
    # Enumerate the active subsets of the two or three passive coefficients.
    best = np.full(values.shape[1],np.inf)
    solve = np.zeros((terms,values.shape[1]))
    parameter_var = np.full((terms,values.shape[1]),np.inf)
    for pattern in range(1,2**terms):
        active = np.flatnonzero([(pattern>>i)&1 for i in range(terms)])
        fit_matrix = basis[:,active]
        if np.linalg.matrix_rank(fit_matrix,tol=1e-8)!=len(active):
            continue
        frac = np.linalg.pinv(fit_matrix,rcond=1e-8)
        coefficients = frac@values
        passive = np.all(coefficients>=-1e-10,axis=0)
        error = np.sum((fit_matrix@coefficients-values)**2,axis=0)
        improved = passive&(error<best)
        if not np.any(improved):
            continue
        positions = np.flatnonzero(improved)
        best[positions] = error[positions]
        solve[:,positions] = 0.
        solve[np.ix_(active,positions)] = coefficients[:,positions]
        parameter_var[:,positions] = 0.
        covariance = np.diag(frac@frac.T)
        variance = np.maximum(error[positions]/max(len(fit_matrix)-len(active),1),1e-8)
        parameter_var[np.ix_(active,positions)] = covariance[:,None]*variance
    return solve,best,parameter_var


def _fresh_planes(terms,bands,native_shape):
    count = int(np.prod(native_shape))
    return (np.full((terms,count),np.nan),np.full(count,np.nan),np.full(count,np.inf),
            np.full((bands,count),np.nan+1j*np.nan),np.full((bands,count),np.inf))


def _fit_all(spectra, masks, counts, widths, minimum):
    observations = spectra.complex_uS.reshape((len(spectra.frequency_ghz),-1))
    memberships = masks.reshape(observations.shape)
    choices = [None] if widths is None else widths
    terms = 2 if widths is None else 3
    model_terms = [(_model_rows(spectra.angular,tau),tau) for tau in choices]
    parameter, scales, square, estimates, sigmas = _fresh_planes(terms,len(spectra.angular),counts.shape)
    for cell, selection in _signature_order(memberships):
        if np.count_nonzero(selection)<minimum:
            continue
        values = observations[:,cell]
        for frequencies,tau in model_terms:
            fit,rss,parameter_var = _linear_subsets(frequencies,values,selection)
            candidate = rss<square[cell]
            included = cell[candidate]
            if not len(included):
                continue
            parameter[:,included] = fit[:,candidate]
            scales[included] = np.nan if tau is None else tau
            square[included] = rss[candidate]
            estimates[:,included] = frequencies@fit[:,candidate]
            sigmas[:,included] = np.sqrt((np.abs(frequencies)**2)@parameter_var[:,candidate])
    res_shape = (len(spectra.frequency_ghz),*counts.shape)
    finite = np.isfinite(square.reshape(counts.shape))
    local = np.sqrt(np.divide(square.reshape(counts.shape),counts,
                             out=np.full(counts.shape,np.inf),where=counts>0))
    return Network(parameter.reshape((terms,*counts.shape)),scales.reshape(counts.shape),
                   local,estimates.reshape(res_shape),sigmas.reshape(res_shape),finite,counts)


def compare(capture, options):
    measured = read(capture,options)
    index = capture.frequency(options.get("witness_frequency_ghz",capture.frequencies[len(capture.frequencies)//2]))
    if measured.acquired[index] is None:
        raise InputError("The selected independent spectral witness lacks its own calibration.")
    if len(measured.frequency_ghz)<5:
        raise InputError("A dispersion comparison requires at least five actual frequencies.")
    allow_min = float_value(options.get("minimum_relaxation_ns",.003),"Earliest allowed relaxation",.0001,1000.)
    allow_max = float_value(options.get("maximum_relaxation_ns",.12),"Latest allowed relaxation",allow_min,1000.)
    n = int_value(options.get("relaxation_trials",25),"Relaxation curve sample count",8,90)
    error_allowance = float_value(options.get("dispersion_witness_gain_uS",3.),"Minimum witness prediction improvement",.01,1e4)
    widths = np.geomspace(allow_min,allow_max,n)
    flags,counts = _training_shapes(measured,index)
    ordinary = _fit_all(measured,flags,counts,None,3)
    relaxation = _fit_all(measured,flags,counts,widths,4)
    supported = measured.native[index]&ordinary.physical&relaxation.physical
    error_plain = np.abs(ordinary.prediction[index]-measured.complex_uS[index])
    error_dispersive = np.abs(relaxation.prediction[index]-measured.complex_uS[index])
    significance = np.maximum(error_allowance,2*np.hypot(measured.noise_uS[index],
                                                       relaxation.predicted_covariance[index]))
    best = (supported&(error_plain-error_dispersive>=error_allowance)
           &(error_dispersive<=significance)&(relaxation.quantity("dc")>.1))
    first,last = measured.complex_uS[[0,-1]]
    loss = last.real-first.real
    cap = last.imag/measured.angular[-1]-first.imag/measured.angular[0]
    return Dispersion(measured,ordinary,relaxation,index,supported,error_plain,error_dispersive,best,loss,cap)
