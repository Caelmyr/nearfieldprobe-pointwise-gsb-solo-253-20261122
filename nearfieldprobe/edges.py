"""Raw-scale material boundary and electrical footprint measurements."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.ndimage import label

from . import materials
from .native import InputError, float_value, int_value


@dataclass(frozen=True)
class BoundaryRead:
    transverse_um: float
    crossing_px: float
    low_um: float
    high_um: float
    steepness: float | None
    overshoot: float
    left_value: float
    right_value: float
    support_fraction: float
    raw_profile: tuple[dict,...]

    def public(self):
        return {"along_edge_coordinate_um":self.transverse_um,"electrical_boundary_px":self.crossing_px,
                "level_10_um":self.low_um,"level_90_um":self.high_um,
                "edge_width_um":abs(self.high_um-self.low_um),"electrical_derivative_at_crossing":self.steepness,
                "observed_overshoot":self.overshoot,"first_plateau":self.left_value,
                "second_plateau":self.right_value,"native_support_fraction":self.support_fraction,
                "raw_profile":list(self.raw_profile)}


@dataclass(frozen=True)
class Edge:
    records: tuple[BoundaryRead,...]
    failures: tuple[dict,...]
    electrical_gradient: np.ndarray
    geometric_gradient: np.ndarray
    gradient_support: np.ndarray
    ridge: np.ndarray
    width: np.ndarray
    overshoot: np.ndarray
    sites: np.ndarray
    facts: dict


@dataclass(frozen=True)
class EdgeSettings:
    axis: str
    corridor: int
    position: float
    plateau: int
    step: float
    minimum_delta: float
    balance_limit: float

    @classmethod
    def parse(cls, capture, box, settings):
        direction = settings.get("edge_axis","x")
        if direction not in ("x","y"):
            raise InputError("Choose a transverse electrical edge axis X or Y.")
        low,high,step = ((box.left,box.right,capture.grid.dx) if direction=="x"
                         else (box.top,box.bottom,capture.grid.dy))
        middle = float_value(settings.get("edge_nominal_px",(low+high-1.)/2.),"Expected boundary coordinate",low,high-1)
        span = int_value(settings.get("edge_corridor_px",min(11,(high-low-1)//2)),"Native edge measurement corridor",4,50)
        plate = int_value(settings.get("edge_plateau_px",3),"Measured samples per electrical plateau",2,span-1)
        baseline = float_value(settings.get("minimum_electrical_step",1.),"Minimum distinct electrical plateau change",.001,10000.)
        allowed = float_value(settings.get("maximum_nonmonotone_fraction",.27),"Maximum reversal fraction along real edge",0.,1.)
        return cls(direction,span,middle,plate,step,baseline,allowed)


def _profile(array, valid, along_index, config, origin, declared_ortho):
    start = max(0,math.floor(config.position)-config.corridor)
    last = min(len(array)-1,math.ceil(config.position)+config.corridor)
    slots = np.arange(start,last+1)
    if len(slots)<config.plateau*2+3:
        return None,"The edge corridor clips both plateau supports."
    observed = valid[slots]
    if not np.all(observed[:config.plateau]) or not np.all(observed[-config.plateau:]):
        return None,"A required plateau has missing original electrical evidence."
    profile = array[slots]
    lo = float(np.median(profile[:config.plateau]))
    hi = float(np.median(profile[-config.plateau:]))
    if abs(hi-lo)<config.minimum_delta:
        return None,"The two actual measured plateaus are not distinguishable."
    relative = (profile-lo)/(hi-lo)
    points = []
    for occupancy in (.1,.5,.9):
        crosses = np.flatnonzero(observed[:-1]&observed[1:]&(relative[:-1]<occupancy)&(relative[1:]>=occupancy))
        if not len(crosses):
            return None,f"No original-supported crossing of the {occupancy:g} level."
        if len(crosses)!=1:
            return None,f"Several supported crossings of level {occupancy:g} are compatible."
        first = int(crosses[0])
        fraction = (occupancy-relative[first])/(relative[first+1]-relative[first])
        points.append((float(slots[first]+fraction),first))
    low,mid,high = points
    if not low[0]<mid[0]<high[0]:
        return None,"The usable crossing locations are out of physical order."
    run = slice(low[1],high[1]+2)
    if not np.all(observed[run]):
        return None,"Between the two crossings one original sample is missing."
    changes = np.diff(relative[run])
    reverse = float(np.count_nonzero(changes<-.02)/max(len(changes),1))
    if reverse>config.balance_limit:
        return None,"The electrical transect is not monotonic within the qualified crossing."
    overshoot = float(max(0.,-np.min(relative[observed]),np.max(relative[observed])-1.))
    strength = float((profile[mid[1]+1]-profile[mid[1]])/config.step)
    rows = tuple({"column_or_row":int(a),"qualified":bool(keep),"electrical_value":float(v) if keep else None,
                  "relative_plateau_position":float(r) if keep else None}
                 for a,keep,v,r in zip(slots,observed,profile,relative))
    return BoundaryRead(declared_ortho,mid[0],origin+low[0]*config.step,origin+high[0]*config.step,
                      strength,overshoot,lo,hi,float(np.mean(observed)),rows),None


def central_difference(data, measured, config):
    raster = data if config.axis=="x" else data.T
    support = measured if config.axis=="x" else measured.T
    valid = np.zeros(raster.shape,dtype=bool)
    result = np.zeros(raster.shape,dtype=float)
    valid[:,1:-1] = support[:,:-2]&support[:,1:-1]&support[:,2:]
    result[:,1:-1] = (raster[:,2:]-raster[:,:-2])/(2*config.step)
    if config.axis=="x":
        return result,valid
    return result.T,valid.T


def measure(capture, frequency, box, options):
    cfg = EdgeSettings.parse(capture,box,options)
    keep = box.mask(capture.shape)
    domain = options.get("edge_quantity","capacitance")
    if domain not in ("capacitance","conductance"):
        raise InputError("Choose an electrical boundary of capacitance or conductance.")
    estimate = materials.recover(capture,options,frequency=frequency)
    data = estimate.capacitance_ff if domain=="capacitance" else estimate.conductance_us
    usable = estimate.support&estimate.physical_passive&estimate.consistency&keep
    geom = capture.array("height")
    geom_visible = capture.array("height_support")&keep
    field_slope,measured = central_difference(data,usable,cfg)
    form_slope,known = central_difference(geom,geom_visible,cfg)
    ridge = np.zeros(capture.shape,dtype=bool)
    w = np.zeros(capture.shape)
    overshoot = np.zeros(capture.shape)
    significant = np.zeros(capture.shape,dtype=bool)
    raw = data if cfg.axis=="x" else data.T
    support = usable if cfg.axis=="x" else usable.T
    rows = []
    excluded = []
    origin = capture.grid.origin_x if cfg.axis=="x" else capture.grid.origin_y
    for along in range(raw.shape[0]):
        if cfg.axis=="x" and not box.top<=along<box.bottom:
            continue
        if cfg.axis=="y" and not box.left<=along<box.right:
            continue
        physical = capture.grid.point(0,along)[1] if cfg.axis=="x" else capture.grid.point(along,0)[0]
        datum,note = _profile(raw[along],support[along],along,cfg,origin,physical)
        if datum is None:
            excluded.append({"row_or_column":along,"reason":note})
            continue
        across = int(round(datum.crossing_px))
        y,x = (along,across) if cfg.axis=="x" else (across,along)
        rows.append(datum)
        ridge[y,x] = True
        w[y,x] = abs(datum.high_um-datum.low_um)
        overshoot[y,x] = datum.overshoot
        significant[y,x] = True
    distribution = [abs(v.high_um-v.low_um) for v in rows]
    if not rows:
        raise InputError("The selected physical corridor has no complete electrical edge profile.")
    positions = np.array([one.crossing_px for one in rows])
    sample_limit = int_value(options.get("maximum_profile_report_rows",8),"Detailed native profile records",1,35)
    take = np.linspace(0,len(rows)-1,min(sample_limit,len(rows))).astype(int)
    factors = [row.public() for index,row in enumerate(rows) if index in take]
    report = {"physical_axis":cfg.axis,"electrical_quantity":domain,"qualified_original_transects":len(rows),
              "incomplete_transects":excluded,"native_profiles":factors,
              "boundary_original_locations_px":[float(x) for x in positions],
              "median_edge_width_um":float(np.median(distribution)),
              "maximum_edge_width_um":float(np.max(distribution)),
              "median_edge_position_um":float(np.median(positions))*cfg.step+origin,
              "median_native_overshoot":float(np.median([one.overshoot for one in rows])),
              "median_steepness":float(np.median([one.steepness for one in rows])),
              "independent_topographic_support_cells":int((known&measured).sum()),
              "method":"First and second plateaus and the fully supported 10–90% transition use only calibrated original sites."}
    return Edge(tuple(rows),tuple(excluded),field_slope,form_slope,measured&known,ridge,w,overshoot,significant,report)


@dataclass(frozen=True)
class Islands:
    components: np.ndarray
    deviation: np.ndarray
    detected: np.ndarray
    support: np.ndarray
    report: dict


def isolated_regions(material, selection, options):
    domain = material.original.capture.array("trace_coupon")
    supported = material.support & material.physical_passive & material.consistency
    control = supported & domain
    if np.count_nonzero(control)<8:
        raise InputError("An independent uniform panel is needed for the region screening reference.")
    reference = float(np.median(material.conductance_us[control]))
    shared = selection & supported
    deviation = material.conductance_us-reference
    alert = float_value(options.get("conductance_region_delta_uS",8.),"Minimum conductance contrast above the reference",.001,10000.)
    count = int_value(options.get("minimum_region_cells",10),"Minimum directly observed same-region cells",2,1000)
    detect = shared & (deviation-2*material.sigma_us> alert)
    schema = np.array([[0,1,0],[1,1,1],[0,1,0]],dtype=np.int8)
    groups,total = label(detect,structure=schema)
    tallied = np.bincount(groups.ravel(),minlength=total+1)
    accepted = np.flatnonzero(tallied>=count)
    accepted = accepted[accepted!=0]
    output = np.zeros(groups.shape,dtype=np.int32)
    facts = []
    board = material.original.capture.grid
    for index, number in enumerate(accepted,1):
        region = groups==number
        output[region]=index
        rows,cols = np.nonzero(region)
        head,tail = board.point(int(cols.min()),int(rows.min())),board.point(int(cols.max()),int(rows.max()))
        facts.append({"component":index,"conductive_cells":int(region.sum()),"mean_excess_uS":float(deviation[region].mean()),
                      "supported_area_um2":float(region.sum()*board.dx*board.dy),"physical_bounding_centres_um":[list(head),list(tail)]})
    report = {"accepted_regions":facts,"common_baseline_G_uS":reference,"signed_excess_requirement_uS":alert,
              "minimum_native_connected_cells":count,"literal_coverage_cells":int(shared.sum()),
              "evidence":"Four-connected components are limited to independently supported original data; no masked area is counted."}
    return Islands(output,deviation,output>0,shared,report)
