"""Same-datum physical scanner registration and independent probe return."""

from dataclasses import dataclass
import math

import numpy as np

from . import materials
from .native import InputError, float_value, int_value


@dataclass(frozen=True)
class Mapping:
    offset_x: int
    offset_y: int
    target_x: np.ndarray
    target_y: np.ndarray
    in_view: np.ndarray
    correlation: float | None
    landmark_support: np.ndarray
    feature_count: int

    def bring(self, target, support):
        observed = self.in_view & support[self.target_y,self.target_x]
        mapped = target[self.target_y,self.target_x]
        return mapped,observed

    def public(self):
        return {"column_offset":self.offset_x,"row_offset":self.offset_y,
                "matched_geometry_cells":int(self.in_view.sum()),
                "landmark_read_correlation":self.correlation,
                "shared_supported_fiducial_cells":self.feature_count}


def _offset(a,b,tolerance):
    if a.datum!=b.datum:
        raise InputError("The independent return identifies a different physical datum.")
    relative = (abs(a.dx-b.dx),abs(a.dy-b.dy))
    if relative[0]>.00001*a.dx or relative[1]>.00001*a.dy:
        raise InputError("Use independently scanned returns on the same physical lateral spacing.")
    nominal = ((a.origin_x-b.origin_x)/b.dx,(a.origin_y-b.origin_y)/b.dy)
    shifts = tuple(int(round(value)) for value in nominal)
    if max(abs(k-v) for k,v in zip(shifts,nominal))>tolerance:
        raise InputError("A fractional registration needs independent transform evidence beyond this exact-grid operation.")
    return shifts


def _moves(source, repeat, x, y):
    rows,cols = np.indices(source.shape)
    yy,xx = rows+y,cols+x
    visible = (xx>=0)&(xx<repeat.shape[1])&(yy>=0)&(yy<repeat.shape[0])
    return np.clip(xx,0,repeat.shape[1]-1),np.clip(yy,0,repeat.shape[0]-1),visible


def _witness(source, repeat, xx, yy, present, options):
    old = source.array("landmark")
    new = repeat.array("landmark")
    if old is None or new is None:
        return None,np.zeros(present.shape,dtype=bool),0
    physical = source.array("landmark_support") & present & repeat.array("landmark_support")[yy,xx]
    feature = (old>float_value(options.get("mark_threshold",.4),"Landmark minimum raw response",.01,10.))
    witnesses = physical&(feature|((new[yy,xx])>.4))
    count = int(witnesses.sum())
    extended = np.count_nonzero(physical)>=12
    if count<6 or not extended:
        return None,witnesses,count
    a = old[physical]
    b = new[yy,xx][physical]
    if np.std(a)<=1e-7 or np.std(b)<=1e-7:
        return None,witnesses,count
    coefficient = float(np.corrcoef(a,b)[0,1])
    return coefficient,witnesses,count


def register(source, repeat, settings):
    if source.input_hash==repeat.input_hash:
        raise InputError("Choose a separately acquired original export for the return.")
    if source.specimen!=repeat.specimen:
        raise InputError("The two scans must identify the same physical specimen.")
    tolerance = float_value(settings.get("lateral_grid_tolerance_px",.05),"Original lattice tolerance",.000001,.24)
    shift_x,shift_y = _offset(source.grid,repeat.grid,tolerance)
    xx,yy,inside = _moves(source,repeat,shift_x,shift_y)
    score,witness,n = _witness(source,repeat,xx,yy,inside,settings)
    threshold = float_value(settings.get("minimum_landmark_correlation",.86),"Independent landmark agreement",.01,1.)
    if score is not None and score<threshold:
        raise InputError("Independent fiducial marks contradict the stated return placement.")
    if not np.any(inside):
        raise InputError("The two recorded scan windows have no physical overlap.")
    return Mapping(shift_x,shift_y,xx,yy,inside,score,witness,n)


@dataclass(frozen=True)
class ReturnCheck:
    source: object
    repeat: object
    registration: Mapping
    shared: np.ndarray
    within: np.ndarray
    uncertainty_limited: np.ndarray
    physical_change: np.ndarray
    missing: np.ndarray
    delta_g: np.ndarray
    delta_c: np.ndarray
    sigma_g: np.ndarray
    sigma_c: np.ndarray
    actual_repeat_g: np.ndarray
    facts: dict


def _locally_ready(estimate):
    return estimate.support&estimate.physical_passive&estimate.consistency


def _nullable_median(data, mask):
    return float(np.median(data[mask])) if np.any(mask) else None


def compare(source, repeat, frequency, box, settings):
    mapping = register(source,repeat,settings)
    nominal = materials.recover(source,settings,frequency=frequency)
    independent = materials.recover(repeat,settings,frequency=frequency)
    accepted_original = _locally_ready(nominal)
    valid_repeat = _locally_ready(independent)
    replacement_g,seen = mapping.bring(independent.conductance_us,valid_repeat)
    replacement_c,_ = mapping.bring(independent.capacitance_ff,valid_repeat)
    repeat_u,_ = mapping.bring(independent.sigma_us,valid_repeat)
    repeat_c,_ = mapping.bring(independent.sigma_ff,valid_repeat)
    region = box.mask(source.shape)
    for_keep = region&accepted_original
    both = seen&for_keep
    if not both.any():
        raise InputError("No retained material readings have original support in both physical scans.")
    d_g = replacement_g-nominal.conductance_us
    d_c = replacement_c-nominal.capacitance_ff
    p_g = np.hypot(repeat_u,nominal.sigma_us)
    p_c = np.hypot(repeat_c,nominal.sigma_ff)
    multiplier = float_value(settings.get("return_sigma_multiple",2.),"Physical repeat allowance factor",.0,10.)
    tol_c = float_value(settings.get("repeat_capacitance_tolerance_ff",.85),"Physical capacitance tolerance in fF",.001,20000.)
    tol_g = float_value(settings.get("repeat_conductance_tolerance_us",6.5),"Physical conductance tolerance in µS",.001,30000.)
    within = both & (np.abs(d_g)+multiplier*p_g<=tol_g)&(np.abs(d_c)+multiplier*p_c<=tol_c)
    contrary = both & ((np.abs(d_g)-multiplier*p_g>tol_g)|(np.abs(d_c)-multiplier*p_c>tol_c))
    defined = within|contrary
    undecided = both&~defined
    missing = for_keep&~seen
    common_sigma_g = _nullable_median(p_g,both)
    common_sigma_c = _nullable_median(p_c,both)
    details = mapping.public()|{
        "common_frequency_ghz":frequency,"original_probe":source.info["probe"],"return_probe":repeat.info["probe"],
        "calibration_of_each_visit":"Independent raw port and approach references are used for each scanner export.",
        "actual_shared_material_cells":int(both.sum()),"supported_cells_within_both_limits":int(within.sum()),
        "independent_physical_deviation_cells":int(contrary.sum()),"uncertainty_overlaps_the_limit_cells":int(undecided.sum()),
        "missing_return_material_cells":int(missing.sum()),"median_independent_conductance_shift_uS":_nullable_median(d_g,both),
        "median_independent_capacitance_shift_fF":_nullable_median(d_c,both),
        "median_joined_conductance_sigma_uS":common_sigma_g,"median_joined_capacitance_sigma_fF":common_sigma_c,
        "adopted_tolerance_uS_fF":[tol_g,tol_c],"sigma_multiple":multiplier,
        "native_source_ranges":{"original":nominal.original.tip.bracket_um,"return":independent.original.tip.bracket_um},
    }
    return ReturnCheck(nominal,independent,mapping,both,within,undecided,contrary,missing,d_g,d_c,p_g,p_c,
                       replacement_g,details)


def use_point(result, column, row):
    matched = bool(result.registration.in_view[row,column])
    target_col = int(result.registration.target_x[row,column]) if matched else None
    target_row = int(result.registration.target_y[row,column]) if matched else None
    reference = {"native_xy":[column,row],"physical_xy_um":list(result.source.original.capture.grid.point(column,row))}
    second = {"native_xy":[target_col,target_row]} if matched else None
    status = ("witnessed_change" if result.physical_change[row,column]
              else "agreement" if result.within[row,column]
              else "bound_overlap" if result.uncertainty_limited[row,column]
              else "missing_native_evidence")
    return {"initial_original_location":reference,"independent_visit_location":second,
            "disposition":status,"witness_exists":matched,
            "material_signed_change_uS_fF":[float(result.delta_g[row,column]),float(result.delta_c[row,column])]
                if result.shared[row,column] else None}


@dataclass(frozen=True)
class RepeatStations:
    accepted: np.ndarray
    envelope_um: np.ndarray
    stable_landmark_area: np.ndarray
    records: tuple[dict,...]


def observed_height_change(a,b,box,options):
    overlap = register(a,b,options)
    previous = a.array("height")
    returned,hold = overlap.bring(b.array("height"),b.array("height_support"))
    keep = hold&a.array("height_support")&box.mask(a.shape)
    delta = returned-previous
    cfg = float_value(options.get("height_repeat_tolerance_um",.025),"Maximum common height mismatch in µm",.001,2.)
    accepted = keep&(np.abs(delta)<=cfg)
    step = int_value(options.get("physical_return_strip_rows",6),"Height trace row group",2,50)
    facts = []
    for row in range(0,keep.shape[0],step):
        end = min(keep.shape[0],row+step)
        qualified = keep[row:end]
        data = delta[row:end][qualified]
        facts.append({"native_rows":[row,end],"paired_native_heights":int(qualified.sum()),
                      "matching_heights":int(accepted[row:end].sum()),
                      "relative_height_rms_um":float(np.linalg.norm(data)/math.sqrt(len(data))) if len(data) else None})
    return RepeatStations(accepted,delta,keep,tuple(facts))
