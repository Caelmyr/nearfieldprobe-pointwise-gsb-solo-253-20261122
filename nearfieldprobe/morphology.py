"""Test which receiver structure is caused by true stage relief."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.ndimage import gaussian_filter

from . import materials
from .native import InputError, complex_parts, float_value, int_value


@dataclass(frozen=True)
class Proxy:
    recover: object
    reference: complex
    sigma: float
    observed: int
    evidence: np.ndarray

    @classmethod
    def read(cls, material, options):
        stack = material.original
        independent = stack.capture.array("trace_coupon")
        stable = material.support & material.physical_passive & material.consistency
        selected = independent&stable
        least = int_value(options.get("minimum_coupon_points",10),"Minimum coupon observations",3,1000)
        if np.count_nonzero(selected)<least:
            raise InputError("The separately marked uniform panel lacks enough observed load points.")
        observations = material.estimated_si[selected]
        baseline = np.median(observations.real)+1j*np.median(observations.imag)
        spread = float(1.4826*np.median(np.abs(observations-baseline)))
        return cls(material,complex(baseline),spread,int(selected.sum()),selected)

    def public(self):
        return {"reference_uniform_panel_load_uS":complex_parts(self.reference*1e6),
                "uniform_panel_residual_uS":self.sigma*1e6,"uniform_panel_observed_points":self.observed}


def _weighted_ncc(a,b,support):
    a,b = a[support],b[support]
    size = len(a)
    if size<3:
        return None
    a = a-a.mean()
    b = b-b.mean()
    norm = math.sqrt(float((a@a)*(b@b)))
    return float(a@b/norm) if norm>1e-16 else None


def _mask_smooth(data,valid,sigma,minimum):
    amplitude = gaussian_filter(np.where(valid,data,0),sigma,mode="constant",cval=0)
    coverage = gaussian_filter(valid.astype(float),sigma,mode="constant",cval=0)
    smooth = np.divide(amplitude,coverage,out=np.full(data.shape,np.nan),where=coverage>=minimum)
    return smooth,coverage


@dataclass(frozen=True)
class ReliefContrast:
    material: object
    nominal_load: np.ndarray
    actual_response: np.ndarray
    contrast_geom: np.ndarray
    material_response: np.ndarray
    material_excess: np.ndarray
    support: np.ndarray
    geometry_supported: np.ndarray
    lifted_proof: np.ndarray
    report: dict


def decompose(capture, frequency, box, options):
    estimate = materials.recover(capture,options,frequency=frequency)
    base = Proxy.read(estimate,options)
    stack = estimate.original
    sweep = capture.sweep(options.get("sweep",0))
    scanned = stack.converted[sweep]
    selected = box.mask(capture.shape)
    seen = stack.valid[sweep]&selected
    qualified = seen&estimate.support&estimate.consistency
    if np.count_nonzero(qualified)<3:
        raise InputError("Select a region with supported same-site receiver, height and approaches.")
    lift = stack.gap_um[sweep]
    nominal_gap = float(capture.array("sweep_height")[sweep])
    reference_nominal = stack.tip.stray_si+stack.tip.factor(nominal_gap)*base.reference
    reference_motion = stack.tip.stray_si+stack.factor[sweep]*base.reference
    geom = reference_motion-reference_nominal
    load = scanned-reference_nominal
    delta = load-geom
    material_excess = estimate.estimated_si-base.reference
    uncertainty = estimate.sigma_si+base.sigma/np.sqrt(base.observed)
    return_bound = float_value(options.get("material_significance",2.),"Required local excess relative to uncertainty",.25,15.)
    strong = qualified&(np.abs(material_excess)>return_bound*uncertainty)
    smooth_width = float_value(options.get("relief_smooth_sigma_px",1.4),"Physical comparison smoothing radius in original pixels",.4,8.)
    smooth_nominal,surface_weight = _mask_smooth(np.abs(load),seen,smooth_width,.72)
    smooth_geometric,_ = _mask_smooth(np.abs(geom),seen,smooth_width,.72)
    supported_relief = seen&(surface_weight>=.72)
    contribution = np.abs(geom[seen])
    if not len(contribution):
        raise InputError("This region has no measured local gap in the nominated scan.")
    coeff = _weighted_ncc(smooth_nominal,smooth_geometric,supported_relief)
    report = base.public()|{
        "recorded_sweep":capture.sweeps[sweep],"nominal_reference_gap_um":nominal_gap,
        "observed_surface_profile_um":_range(capture.array("height"),seen),
        "typical_geometric_false_contrast_uS":float(np.median(contribution))*1e6,
        "observed_topographic_pattern_correlation":coeff,
        "qualified_material_cells":int(np.sum(qualified)),
        "spatial_load_excess_cells":int(np.sum(strong)),
        "common_source_sha256":capture.input_hash,
        "source_method":"Measured height changes the probe response on the independent uniform coupon; maps separate this predicted lift term from the locally observed excess.",
    }
    return ReliefContrast(estimate,reference_nominal,load,geom,delta,material_excess,qualified,seen,strong,report)


def _range(array, valid):
    data = array[valid]
    return [float(data.min()),float(data.max())] if len(data) else None


@dataclass(frozen=True)
class HeightLane:
    comparison: np.ndarray
    present: np.ndarray
    gradual: np.ndarray
    abrupt: np.ndarray
    relief: np.ndarray
    return_drift: np.ndarray
    report: dict


def _differences(surface, admitted, dx, dy):
    left = np.zeros(admitted.shape,dtype=bool)
    high = np.zeros(admitted.shape,dtype=bool)
    left[:,1:-1] = admitted[:,:-2]&admitted[:,1:-1]&admitted[:,2:]
    high[1:-1,:] = admitted[:-2,:]&admitted[1:-1,:]&admitted[2:,:]
    zx = np.zeros(surface.shape)
    zy = np.zeros(surface.shape)
    zx[:,1:-1] = (surface[:,2:]-surface[:,:-2])/(2*dx)
    zy[1:-1,:] = (surface[2:,:]-surface[:-2,:])/(2*dy)
    return np.hypot(zx,zy),left&high


def row_travel(capture, frequency, box, options):
    stack = materials.open_stack(capture,options,frequency=frequency)
    first = capture.sweep(options.get("sweep",0))
    second = capture.sweep(options.get("second_sweep",min(1,capture.count-1)))
    if first==second or capture.info["scan_direction"][first]==capture.info["scan_direction"][second]:
        raise InputError("Choose two different recorded travel directions.")
    threshold = float_value(options.get("maximum_travel_deviation_uS",11.),"Travel-dependent residual limit in µS",.001,1e4)
    support = stack.valid[first]&stack.valid[second]&box.mask(capture.shape)
    a = stack.tip.recover_si(stack.converted[first],stack.gap_um[first])
    b = stack.tip.recover_si(stack.converted[second],stack.gap_um[second])
    difference = (a-b)*1e6
    control = capture.array("height")
    gradient,field_valid = _differences(control,capture.array("height_support"),capture.grid.dx,capture.grid.dy)
    topography = field_valid&support
    bound = float_value(options.get("abrupt_relief_slope",.22),"Slope indicating steep surface",.0001,20.)
    transition = gradient>bound
    section = support&(np.abs(difference)>threshold)
    row_statistics = []
    shape = capture.shape
    if not support.any():
        raise InputError("Two directions do not measure overlapping locations at this frequency.")
    for row in range(shape[0]):
        reliable = support[row]
        if not reliable.any():
            continue
        discrepancy = float(np.median(np.abs(difference[row,reliable])))
        elapsed = abs(capture.clock(first,row)["elapsed_s"]-capture.clock(second,row)["elapsed_s"])
        row_statistics.append({"row":row,"separate_supported_cells":int(reliable.sum()),
                               "start_time_difference_s":elapsed,"corrected_disagreement_median_uS":discrepancy})
    evidence = {"first_travel":capture.sweeps[first],"second_travel":capture.sweeps[second],
                "row_observations":row_statistics,"threshold_uS":threshold,
                "both_directions_physical_points":int(support.sum()),
                "beyond_travel_residual_limit":int(section.sum()),
                "steep_area_qualified_cells":int(np.sum(topography&transition)),
                "steep_area_travel_disagreement":int(np.sum(topography&transition&section)),
                "smooth_area_travel_disagreement":int(np.sum(topography&~transition&section))}
    return HeightLane(difference,support,topography&~transition,topography&transition,gradient,section,evidence)


def site_crossing(capture, frequency, column, row, options):
    estimate = materials.recover(capture,options,frequency=frequency)
    stack = estimate.original
    width = int_value(options.get("query_original_radius",3),"Native window radius",1,16)
    ymax,xmax = capture.shape
    crop = (slice(max(0,row-width),min(ymax,row+width+1)),slice(max(0,column-width),min(xmax,column+width+1)))
    valid = estimate.support[crop] & estimate.consistency[crop]
    rows = []
    for index, sweep in enumerate(capture.sweeps):
        gap = stack.gap_um[index][crop]
        sensed = stack.converted[index][crop]*1e6
        use = valid & stack.valid[index][crop]
        if not use.any():
            continue
        rows.append({"source_sweep":sweep,"native_gap_range_um":_range(gap,use),
                     "read_in_phase_mean_uS":float(sensed.real[use].mean()),
                     "read_quadrature_mean_uS":float(sensed.imag[use].mean()),
                     "observed_cells":int(use.sum())})
    if not rows:
        raise InputError("No source sweep supports the physical sample window.")
    return rows
