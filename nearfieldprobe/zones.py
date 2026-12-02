"""Native material bounds on independently described physical areas."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt, label

from . import materials, repeats
from .native import InputError, float_value, int_value, key_value, object_value, sequence
from .source_tools.spatial import read_polygon
from .source_tools.values import InputError as GeometryError


@dataclass(frozen=True)
class Area:
    name: str
    vertices: list
    selector: np.ndarray
    minimum_conductance: float
    minimum_capacitance: float
    fraction: float


@dataclass(frozen=True)
class Positions:
    within: np.ndarray
    outside: np.ndarray
    inconclusive: np.ndarray
    undefined: np.ndarray


def definitions(capture, box, options):
    fallback = [{"name":"whole-window","vertices":[[box.left,box.top],[box.right-1,box.top],
                 [box.right-1,box.bottom-1],[box.left,box.bottom-1]]}]
    raw = sequence(options.get("physical_areas",fallback),"Independent material areas",1,8)
    accepted = []
    identifiers = set()
    for one in raw:
        request = object_value(one,"Physical area")
        name = key_value(request.get("name"),"Physical area identifier")
        if name in identifiers:
            raise InputError("Physical area names must be different.")
        try:
            polygon,zone = read_polygon(request.get("vertices"),capture.shape)
        except GeometryError as exc:
            raise InputError(str(exc)) from exc
        zone &= box.mask(capture.shape)
        if np.count_nonzero(zone)<4:
            raise InputError("Each physical area needs four original pixel centres inside the window.")
        lower_g = float_value(request.get("minimum_conductance_uS",10.),"Area minimum conductance in µS",.01,1e5)
        lower_c = float_value(request.get("minimum_capacitance_ff",5.),"Area minimum capacitance in fF",.01,1e5)
        proportion = float_value(request.get("required_area_fraction",.6),"Fraction needing two supported limits",.001,1.)
        accepted.append(Area(name,polygon.tolist(),zone,lower_g,lower_c,proportion))
        identifiers.add(name)
    return tuple(accepted)


def _positions(known, conductance, capacitance, spread_g, spread_c, region, factor):
    selection = region.selector
    observation = selection&known
    g_high = conductance+factor*spread_g
    g_low = conductance-factor*spread_g
    c_high = capacitance+factor*spread_c
    c_low = capacitance-factor*spread_c
    within = observation&(g_low>=region.minimum_conductance)&(c_low>=region.minimum_capacitance)
    outside = observation&((g_high<region.minimum_conductance)|(c_high<region.minimum_capacitance))
    return Positions(within,outside,observation&~(within|outside),selection&~known)


def _summary(zone, observed, pitch_um2, thresholds):
    original_area = int(zone.selector.sum())
    observed_minimum = int(observed.within.sum())
    definite_refusal = int(observed.outside.sum())
    original_possible_upper = original_area-definite_refusal
    ratio_lo, ratio_hi = observed_minimum/original_area,original_possible_upper/original_area
    if ratio_lo>=zone.fraction:
        state = "proved"
    elif ratio_hi<zone.fraction:
        state = "excluded"
    else:
        state = "insufficient"
    common_without_gaps = zone.selector&~observed.undefined
    gap_distance = distance_transform_edt(np.pad(common_without_gaps,1))[1:-1,1:-1]
    return {"physical_area":zone.name,"native_polygon":zone.vertices,
            "original_supported_area_um2":[observed_minimum*pitch_um2,original_possible_upper*pitch_um2],
            "area_coverage_fraction_bounds":[ratio_lo,ratio_hi],"native_grid_area_um2":original_area*pitch_um2,
            "classification":state,"required_fraction":zone.fraction,"qualified_original_points":observed_minimum,
            "observed_impossible_points":definite_refusal,"possible_but_uncertain_cells":int(observed.inconclusive.sum()),
            "missing_physical_points":int(observed.undefined.sum()),"supported_core_clearance_px":float(np.max(gap_distance)),
            "simultaneous_lower_limits_uS_fF":[zone.minimum_conductance,zone.minimum_capacitance],
            "propagated_conditional_sigma_multiple":thresholds}


def _data(one):
    return (one.support&one.physical_passive&one.consistency,
            one.conductance_us,one.capacitance_ff,one.sigma_us,one.sigma_ff)


def analyse(capture, frequency, box, options):
    subject = materials.recover(capture,options,frequency=frequency)
    target = definitions(capture,box,options)
    sigma = float_value(options.get("area_sigma_multiple",2.),"Conditional uncertainty propagation multiple",0.,10.)
    prepared = _data(subject)
    domains = tuple(_positions(*prepared,one,sigma) for one in target)
    footprints = [np.logical_or.reduce([getattr(zone,category) for zone in domains])
                  for category in ("within","outside","inconclusive","undefined")]
    facts = [_summary(one,present,capture.grid.dx*capture.grid.dy,sigma)
             for one,present in zip(target,domains)]
    common = np.logical_or.reduce([zone.selector for zone in target])
    return footprints,common,{"material_area_witnesses":facts,
                             "qualification_basis":"Every position needs the same physical conductance and capacitance lower limits. Missing area is included only in the possible bound."}


def compare(capture, returned, frequency, box, options):
    target = definitions(capture,box,options)
    mapping = repeats.register(capture,returned,options)
    original = materials.recover(capture,options,frequency=frequency)
    return_native = materials.recover(returned,options,frequency=frequency)
    old_valid,*older_maps = _data(original)
    native_valid,*newer_maps = _data(return_native)
    projected = [mapping.bring(field,native_valid) for field in newer_maps]
    sigma = float_value(options.get("area_sigma_multiple",2.),"Conditional uncertainty propagation multiple",0.,10.)
    all_area = np.logical_or.reduce([zone.selector for zone in target])
    monitored = projected[0][1]
    results = []
    definite_change = np.zeros(capture.shape,dtype=bool)
    admitted_both_visits = np.zeros(capture.shape,dtype=bool)
    for zone in target:
        earlier = _positions(old_valid,*older_maps,zone,sigma)
        later = _positions(monitored,*(field for field,_ in projected),zone,sigma)
        witnessed_out = earlier.within&later.outside
        witnessed_in = earlier.outside&later.within
        overlap = (earlier.within|earlier.outside|earlier.inconclusive)&(later.within|later.outside|later.inconclusive)
        definite_change |= witnessed_out|witnessed_in
        admitted_both_visits |= overlap
        results.append({"physical_area":zone.name,
                        "original_qualification":_summary(zone,earlier,capture.grid.dx*capture.grid.dy,sigma),
                        "independent_return_qualification":_summary(zone,later,capture.grid.dx*capture.grid.dy,sigma),
                        "original_pass_became_excluded":int(witnessed_out.sum()),
                        "original_excluded_became_pass":int(witnessed_in.sum()),
                        "absence_in_return_from_present_original":int((old_valid&zone.selector&~monitored).sum()),
                        "supported_shared_cells":int(overlap.sum())})
    return definite_change,admitted_both_visits,all_area,{"area_return_dispositions":results,"physical_datum_transform":mapping.public()}


def largest_measured_island(detected, visit, options):
    minimum_cells = int_value(options.get("minimum_return_contiguous_cells",8),"Minimum contiguous return area",1,50000)
    classes,num = label(detected&visit)
    support_size = np.bincount(classes.ravel(),minlength=num+1)
    support_size[0] = 0
    record = int(support_size.max())
    supported = np.isin(classes,np.flatnonzero(support_size>=minimum_cells))
    return supported,record
