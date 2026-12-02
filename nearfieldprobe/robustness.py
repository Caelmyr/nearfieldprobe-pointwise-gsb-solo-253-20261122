"""Outcome bounds for independently declared tip-height and port receiver uncertainty."""

from dataclasses import dataclass

import numpy as np

from . import calibration, materials
from .native import InputError, float_value, int_value


@dataclass(frozen=True)
class Uncertainty:
    g_low: np.ndarray
    g_high: np.ndarray
    c_low: np.ndarray
    c_high: np.ndarray
    variability: np.ndarray
    valid: np.ndarray
    panel_common: np.ndarray
    resolved: np.ndarray
    worst_scene: np.ndarray
    facts: dict


@dataclass(frozen=True)
class Hypothesis:
    name: str
    offset_um: float
    stage_gradient: float
    source_u: float
    source_v: float

    def public(self, measurements):
        return {"case":self.name,"independent_height_offset_um":self.offset_um,
                "recorded_stage_skew_um":self.stage_gradient,
                "receiver_i_offset":self.source_u,"receiver_q_offset":self.source_v,
                "admitted_original_points":int(measurements.sum())}


def scan_cases(options, uncertainty):
    height = float_value(options.get("uniform_gap_offset_um",.012),"Systematic height offset in µm",0.,10.)
    lean = float_value(options.get("stage_tilt_amplitude_um",.02),"Stage tilt range in µm",0.,10.)
    receiver = float_value(options.get("receiver_common_offset",uncertainty),"Whole-channel receiver offset",0.,.1)
    return (Hypothesis("nominal",0.,0.,0.,0.),
            Hypothesis("low height",-height,0.,0.,0.),Hypothesis("high height",height,0.,0.,0.),
            Hypothesis("negative tilt",0.,-lean,0.,0.),Hypothesis("positive tilt",0.,lean,0.,0.),
            Hypothesis("in-phase receiver shift",0.,0.,receiver,0.),
            Hypothesis("quadrature receiver shift",0.,0.,0.,receiver),
            Hypothesis("reverse receiver phase shift",0.,0.,-receiver,-receiver))


def _vary(initial, scenario, options):
    source = initial.capture
    frequency = initial.frequency_index
    shifted_image = source.array("raw")[frequency]+complex(scenario.source_u,scenario.source_v)
    inferred, numerical = initial.port.correct(shifted_image)
    read_y, fractional = calibration.admittance(inferred,source.info["impedance_ohm"])
    physical_columns = np.linspace(-1.,1.,source.grid.width)[None,None,:]
    gap = initial.gap_um+scenario.stage_gradient*physical_columns+scenario.offset_um
    supported = initial.valid&numerical&fractional&initial.tip.supported(gap)
    sd = initial.uncertainty
    stack = materials.ScanStack(source,frequency,initial.port,initial.tip,inferred,read_y,supported,gap,initial.tip.factor(gap),sd)
    return materials._fit_stack(stack,options,None,None)


def _common_domain(items):
    return np.logical_and.reduce([one.support&one.physical_passive&one.consistency for one in items])


def _interval(values, field_supported):
    support = np.broadcast_to(field_supported,values.shape)
    low = np.min(np.where(support,values,np.inf),axis=0)
    high = np.max(np.where(support,values,-np.inf),axis=0)
    return np.where(field_supported,low,np.nan),np.where(field_supported,high,np.nan)


def _distance(g,c,options):
    G = float_value(options.get("allowed_G_span_uS",6.),"Maximum conductance range in µS",.001,1e5)
    C = float_value(options.get("allowed_C_span_fF",.5),"Maximum capacitance range in fF",.001,1e5)
    frac = np.hypot(g/G,c/C)
    return G,C,frac


def read(capture, frequency, box, options):
    initial = materials.open_stack(capture,options,frequency=frequency)
    variants = scan_cases(options,capture.standards.sigma)
    fits = tuple(_vary(initial,scenario,options) for scenario in variants)
    region = box.mask(capture.shape)
    shared = _common_domain(fits)&region
    original = fits[0].support&fits[0].consistency&fits[0].physical_passive&region
    if not shared.any():
        raise InputError("Every selected native point loses support in at least one declared measurement condition.")
    g = np.stack([one.conductance_us for one in fits])
    c = np.stack([one.capacitance_ff for one in fits])
    g_low,g_high = _interval(g,shared)
    c_low,c_high = _interval(c,shared)
    g_limit,c_limit,relative = _distance(g_high-g_low,c_high-c_low,options)
    fit_bounds = (g_high-g_low<=g_limit)&(c_high-c_low<=c_limit)
    qualifies = fit_bounds&shared
    severity = np.hypot(np.abs((g-g[0])/g_limit),np.abs((c-c[0])/c_limit))
    scene = np.argmax(np.where(shared[None,:,:],severity,-1),axis=0)
    source_facts = []
    for pass_index,(condition,variant) in enumerate(zip(variants,fits)):
        observed = variant.support&variant.consistency&variant.physical_passive&region
        finite = shared & np.isfinite(severity[pass_index])
        worst = float(np.max(severity[pass_index][finite])) if finite.any() else None
        source_facts.append(condition.public(observed)|{"max_condition_distance":worst,
                            "nominal_points_lost":int(np.sum(original&~observed))})
    source_notes = {"all_declared_cases":source_facts,"original_scan_frequency_ghz":frequency,
                    "selected_roi":box.as_list(),"nominal_supported_pixels":int(original.sum()),
                    "pixels_with_all_cases_observed":int(shared.sum()),"natively_stable_cells":int(qualifies.sum()),
                    "excluded_by_case_availability":int(np.sum(original&~shared)),
                    "conditional_limits_uS_fF":[g_limit,c_limit],
                    "uncertainty_scope":"Declared systematic alternatives are replayed on the original values. The envelope spans these cases, conditional on the reference plane and model."}
    return Uncertainty(g_low,g_high,c_low,c_high,relative,shared,original,qualifies,scene,source_notes)


def moment_blocks(capture, frequency, settings):
    """Compare separated physical approach subsets without pretending dense repeats."""
    basis = materials.open_stack(capture,settings,frequency=frequency)
    if capture.count<4:
        raise InputError("Use at least four separately observed original approaches.")
    limit = int_value(settings.get("minimum_repeated_block",2),"Minimum measured approaches in either block",2,capture.count//2)
    by_distance = np.argsort(capture.array("sweep_height"))
    early = by_distance[:limit]
    late = by_distance[-limit:]
    mask_shape = (capture.count,1,1)
    selector = np.arange(capture.count)
    groups = [np.isin(selector,part).reshape(mask_shape) for part in (early,late)]
    evaluated = [materials._fit_stack(basis,settings,None,selection) for selection in groups]
    qualification = evaluated[0].support&evaluated[1].support&evaluated[0].consistency&evaluated[1].consistency
    g_difference = evaluated[1].conductance_us-evaluated[0].conductance_us
    c_difference = evaluated[1].capacitance_ff-evaluated[0].capacitance_ff
    combined_sigma = np.hypot(evaluated[0].sigma_us,evaluated[1].sigma_us)
    scaled = np.hypot(g_difference,2*np.pi*frequency*c_difference)/combined_sigma
    row = {"low_approach_original_sweeps":[capture.sweeps[index] for index in early],
           "high_approach_original_sweeps":[capture.sweeps[index] for index in late],
           "shared_material_evidence_cells":int(qualification.sum()),
           "association_with_model":"Both estimates recover the same local SI quantity from disjoint low and high gap observations.",
           "low_gap_lower_bound_um":float(capture.array("sweep_height")[early].min()),
           "high_gap_upper_bound_um":float(capture.array("sweep_height")[late].max())}
    return g_difference,c_difference,scaled,qualification,row
