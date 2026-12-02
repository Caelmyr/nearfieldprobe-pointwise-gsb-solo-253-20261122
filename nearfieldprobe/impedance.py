"""Equivalent impedance of the same passive material over the recorded frequency span."""

from dataclasses import dataclass

import numpy as np

from . import spectra
from .native import InputError, float_value


@dataclass(frozen=True)
class Equivalence:
    reciprocal: np.ndarray
    sigma_ohm: np.ndarray
    support: np.ndarray
    parallel_loss: np.ndarray
    series_fF: np.ndarray
    capacitive: np.ndarray
    negative_loss_compatible: np.ndarray
    model_value: np.ndarray


def reciprocal(load_uS, noise_uS, support, minimum_us, allowed_uncertainty):
    y = load_uS*1e-6
    sigma_y = noise_uS*1e-6
    linear = np.abs(y)
    lower = linear-allowed_uncertainty*sigma_y
    use = support&np.isfinite(lower)&(lower>=minimum_us*1e-6)
    resistance = np.divide(1.,y,where=use,out=np.full(y.shape,np.nan+1j*np.nan))
    sigma_z = np.divide(sigma_y,np.maximum(lower,1e-15)**2,where=use,out=np.full(y.shape,np.nan))
    current = np.abs(sigma_z)
    return resistance,current,use


def impedance(capture, settings, response, at):
    detector = float_value(settings.get("minimum_impedance_load_uS",.5),"Minimum physical admittance magnitude",.001,1e6)
    interval = float_value(settings.get("impedance_error_multiple",2.),"Conditional propagated width factor",.0,10.)
    source = response.complex_uS[at]
    sigma = response.noise_uS[at]
    measure = response.native[at]
    res,spread,reliable = reciprocal(source,sigma,measure,detector,interval)
    inductive = -(res.imag+interval*spread)>0
    w = 2*np.pi*response.frequency_ghz[at]*1e9
    series_cap = np.divide(-1e15,w*res.imag,out=np.full(res.shape,np.nan),where=reliable&inductive)
    positive_imag = source.imag>interval*sigma
    t = np.divide(source.real,source.imag,where=reliable&positive_imag,out=np.full(res.shape,np.nan))
    perhaps_negative = reliable&(source.real-interval*sigma<=0.)
    return Equivalence(res,spread,reliable,t,series_cap,reliable&positive_imag,perhaps_negative,source)


def _summarize(equiv, use):
    r = equiv.reciprocal
    bound = equiv.support&use
    values = r[bound]
    if len(values)==0:
        return {"reliable_native_cells":0,"series_resistance_median_ohm":None,
                "series_reactance_median_ohm":None,"conditional_impedance_error_median_ohm":None}
    return {"reliable_native_cells":int(bound.sum()),"series_resistance_median_ohm":float(np.median(values.real)),
            "series_reactance_median_ohm":float(np.median(values.imag)),
            "conditional_impedance_error_median_ohm":float(np.median(equiv.sigma_ohm[bound])),
            "capacitive_support_cells":int(np.sum(bound&equiv.capacitive)),
            "zero_or_negative_loss_within_conditional_interval":int(np.sum(bound&equiv.negative_loss_compatible))}


def view(capture, options, frequency, region):
    measured = spectra.read(capture,options)
    at = capture.frequency(frequency)
    definition = impedance(capture,options,measured,at)
    report = []
    lowest = []
    for index,freq in enumerate(measured.frequency_ghz):
        value = impedance(capture,options,measured,index)
        required = value.support & region
        estimate = _summarize(value,region)
        estimate.update({"frequency_ghz":float(freq)})
        report.append(estimate)
        lowest.append(required)
    count = np.sum(lowest,axis=0,dtype=np.int8)
    even = region&(count==len(measured.frequency_ghz))
    if not np.any(definition.support&region):
        raise InputError("The selected measured admittance is too close to zero for finite reciprocal estimates.")
    detail = _summarize(definition,region)
    detail.update({"requested_frequency_ghz":frequency,"independent_frequency_rows":report,
                   "native_sites_with_reliable_all_frequency_reciprocal":int(even.sum()),
                   "physical_units":"Ohms for Z, femtofarads for series capacitance and dimensionless G/B loss.",
                   "qualified_inverse":"The magnitude of every allowed complex Y must be separated from zero. No replacement is assigned to the missing or singular inverse."})
    return definition,count,detail


@dataclass(frozen=True)
class Growth:
    slope_loss: np.ndarray
    ratio: np.ndarray
    intercept_loss: np.ndarray
    model_std: np.ndarray
    error_bound: np.ndarray
    included: np.ndarray
    measurable: np.ndarray
    frequency_span: np.ndarray
    support: np.ndarray
    facts: dict


def loss_growth(capture, options, region):
    spectrum = spectra.read(capture,options)
    observed = region[None,:,:]&spectrum.native
    g = spectrum.complex_uS.real
    w = np.where(observed,1./np.maximum(spectrum.noise_uS**2,1e-8),0)
    f = spectrum.frequency_ghz[:,None,None]
    sum_weights = w.sum(axis=0)
    limit = observed.sum(axis=0)
    weighted_g = np.divide(np.sum(np.where(observed,g*w,0),axis=0),sum_weights,
                          out=np.full(region.shape,np.nan),where=sum_weights>0)
    weighted_f = np.divide(np.sum(f*w,axis=0),sum_weights,out=np.full(region.shape,np.nan),where=sum_weights>0)
    displaced = f-weighted_f
    extent = np.sum(np.where(observed,w*displaced**2,0),axis=0)
    trend = np.divide(np.sum(np.where(observed,w*displaced*(g-weighted_g),0),axis=0),extent,
                      out=np.full(region.shape,np.nan),where=extent>0)
    local_intercept = weighted_g-trend*weighted_f
    error = g-(trend*f+local_intercept)
    ss = np.sum(np.where(observed,error**2*w,0),axis=0)
    rms = np.sqrt(np.divide(ss,sum_weights,out=np.full(region.shape,np.nan),where=sum_weights>0))
    grade = np.maximum(1.,np.divide(ss,limit-2,out=np.full(region.shape,np.nan),where=limit>2))
    stderr = np.sqrt(np.divide(grade,extent,out=np.full(region.shape,np.nan),where=extent>0))
    f_first = np.min(np.where(observed,f,np.inf),axis=0)
    f_last = np.max(np.where(observed,f,-np.inf),axis=0)
    observed_width = np.where(limit>0,f_last-f_first,np.nan)
    minimum_span = float_value(options.get("minimum_loss_frequency_span_ghz",2.),"Minimum separately observed spectral span",.001,100.)
    error_multiplier = float_value(options.get("conductance_slope_multiple",2.5),"Qualification multiple for loss slope",.1,20.)
    support = (limit>=3)&(observed_width>=minimum_span)&np.isfinite(trend)&np.isfinite(stderr)
    ratio = np.divide(trend,stderr,out=np.full(region.shape,np.nan),where=support&(stderr>0))
    qualified = support&(np.abs(ratio)>=error_multiplier)
    descending,ascending = qualified&(trend<0),qualified&(trend>0)
    notes = {"support_minimum_span_ghz":minimum_span,"actual_sweep_frequencies_ghz":spectrum.frequency_ghz.tolist(),
             "native_sites_with_three_or_more_true_observations":int((limit>=3).sum()),
             "native_sites_with_supported_slope":int(support.sum()),
             "native_increasing_loss_slope":int(ascending.sum()),"native_decreasing_loss_slope":int(descending.sum()),
             "selected_slope_uncertainty_multiple":error_multiplier,
             "interpretation":"A signed local linear trend compares actually measured, independently calibrated material conductance across frequency. This is separate from fitting a unique dispersive dielectric law."}
    return Growth(trend,ratio,local_intercept,rms,stderr,limit,qualified,observed_width,support,notes)
