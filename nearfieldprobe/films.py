"""Response profiles for a layered coupon under separately measured lift scans."""

from dataclasses import dataclass

import numpy as np

from . import materials
from .native import InputError, float_value, int_value, points


@dataclass(frozen=True)
class Profile:
    depth_um: float
    front_si: np.ndarray
    buried_si: np.ndarray
    residual: np.ndarray
    model_error: np.ndarray
    slope_angle: np.ndarray
    trained: np.ndarray
    estimate: np.ndarray
    surface_sigma_uS: np.ndarray
    buried_sigma_uS: np.ndarray

    def public(self, row, column):
        valid = bool(self.trained[row,column])

        def parts(z):
            return [float(z.real)*1e6,float(z.imag)*1e6]

        return {"depth_um":self.depth_um,"native_fit_supported":valid,
                "surface_admittance_uS":parts(self.front_si[row,column]) if valid else None,
                "buried_admittance_uS":parts(self.buried_si[row,column]) if valid else None,
                "training_rms_uS":float(self.residual[row,column]) if valid else None,
                "condition_separation":float(self.slope_angle[row,column]) if valid else None,
                "surface_component_sigma_uS":float(self.surface_sigma_uS[row,column]) if valid else None,
                "buried_component_sigma_uS":float(self.buried_sigma_uS[row,column]) if valid else None,
                "witness_error_uS":float(self.model_error[row,column]) if valid and np.isfinite(self.model_error[row,column]) else None}


@dataclass(frozen=True)
class Layered:
    qualified: np.ndarray
    independent_supported: np.ndarray
    identified_depth: np.ndarray
    range_low: np.ndarray
    range_high: np.ndarray
    buried_conductance: np.ndarray
    buried_capacitance: np.ndarray
    near_equivalent_count: np.ndarray
    measured_discrimination: np.ndarray
    witness_prediction_error: np.ndarray
    raw_supported: np.ndarray
    facts: dict


def _candidate(stack, depth, field_length):
    factor = stack.tip.factor(stack.gap_um+depth)
    return factor*np.exp(-depth/field_length)


def _layer_fit(stack, height, depth, attenuation, train, held, min_separation):
    front = stack.factor
    film = _candidate(stack,depth,attenuation)
    difference = stack.converted-stack.tip.stray_si
    weight = np.where(train,1./stack.uncertainty**2,0.)
    power_a = np.sum(weight*front**2,axis=0)
    power_b = np.sum(weight*film**2,axis=0)
    mixed = np.sum(weight*front*film,axis=0)
    v_a = np.sum(np.where(train,weight*front*difference,0.),axis=0)
    v_b = np.sum(np.where(train,weight*film*difference,0.),axis=0)
    determinant = power_a*power_b-mixed**2
    use_magnitude = power_a*power_b
    independence = np.sqrt(np.maximum(np.divide(determinant,use_magnitude,
                                                out=np.zeros(power_a.shape),where=use_magnitude>0),0))
    supported = (independence>=min_separation)&(np.sum(train,axis=0)>=height)
    a = np.divide(power_b*v_a-mixed*v_b,determinant,out=np.full(power_a.shape,np.nan+1j*np.nan),where=supported)
    b = np.divide(power_a*v_b-mixed*v_a,determinant,out=np.full(power_a.shape,np.nan+1j*np.nan),where=supported)
    magnitude = np.abs(front*a+film*b-difference)
    rms = np.sqrt(np.divide(np.sum(np.where(train,magnitude**2,0),axis=0),np.sum(train,axis=0),
                            out=np.full(power_a.shape,np.nan),where=supported))*1e6
    independent = np.where(stack.valid[held]&supported,magnitude[held]*1e6,np.nan)
    baseline = (front[held]*a+film[held]*b+stack.tip.stray_si)*1e6
    sigma_surface = 1e6*np.sqrt(np.divide(power_b,determinant,out=np.full(power_a.shape,np.nan),where=supported))
    sigma_layer = 1e6*np.sqrt(np.divide(power_a,determinant,out=np.full(power_a.shape,np.nan),where=supported))
    return Profile(depth,a,b,rms,independent,independence,supported,baseline,sigma_surface,sigma_layer)


def _grid(settings, capture):
    floor = float_value(settings.get("minimum_layer_depth_um",.08),"Shallowest nominated layer in µm",.015,20.)
    ceiling = float_value(settings.get("maximum_layer_depth_um",1.2),"Deepest nominated layer in µm",floor,25.)
    if ceiling-floor<.01:
        raise InputError("Two distinct physical depth hypotheses are required.")
    samples = int_value(settings.get("physical_depth_trials",23),"Depth samples",5,90)
    spacing = float_value(settings.get("screening_length_um",.60),"Declared evanescent screening length",.015,20.)
    held = capture.sweep(settings.get("witness_sweep",min(2,capture.count-1)))
    if capture.count<5:
        raise InputError("Layered witness needs at least five independent measured heights.")
    return np.linspace(floor,ceiling,samples),spacing,held


def _extreme(values, admitted, mode):
    fill = np.inf if mode=="min" else -np.inf
    gathered = np.where(admitted,values,fill)
    pick = np.min if mode=="min" else np.max
    outcome = pick(gathered,axis=0)
    return np.where(np.any(admitted,axis=0),outcome,np.nan)


def _available_parameters(trials, options, witness, largest_g):
    train_rms = np.stack([item.residual for item in trials])
    physical_gain = np.stack([item.buried_si for item in trials])
    front = np.stack([item.front_si for item in trials])
    fit = np.stack([item.trained for item in trials])
    rad = float_value(options.get("minimum_layer_signal_uS",15.),"Minimum independently resolvable buried load",.01,1e6)
    margin = float_value(options.get("maximum_layer_train_rms_uS",2.0),"Maximum training RMS for layer hypotheses",.01,1e6)
    sigma_a = np.stack([item.surface_sigma_uS for item in trials])
    sigma_b = np.stack([item.buried_sigma_uS for item in trials])
    positive = (front.real*1e6+2*sigma_a>=-largest_g)&(physical_gain.real*1e6+2*sigma_b>=-largest_g)
    sufficiently_visible = np.abs(physical_gain)*1e6+2*sigma_b>=rad
    plausible = fit & positive & sufficiently_visible & (train_rms<=margin)
    witness_amplitude = np.stack([r.model_error for r in trials])
    adopted = plausible & np.isfinite(witness_amplitude)
    error_limit = float_value(options.get("layer_witness_error_uS",3.0),"Maximum held lift error in µS",.001,1e6)
    verified = adopted&(witness_amplitude<=np.hypot(error_limit,witness[None,:,:])*2)
    amount = np.count_nonzero(verified,axis=0)
    return plausible,verified,amount


def _range_rows(profiles, column, row):
    return [item.public(row,column) for item in profiles]


def analyse(capture, frequency, box, options):
    steps,length,withheld = _grid(options,capture)
    board = materials.open_stack(capture,options,frequency=frequency)
    training = board.valid.copy()
    training[withheld] = False
    tip_subspace = float_value(options.get("minimum_layer_separation",.008),"Minimum resolved independent layer directions",.001,.95)
    training_repeats = int_value(options.get("minimum_layer_lifts",4),"Minimum observed training lifts",4,capture.count-1)
    measured_region = box.mask(capture.shape)
    profiles = tuple(_layer_fit(board,training_repeats,float(d),length,training,withheld,tip_subspace) for d in steps)
    nominal_fit,consistent,amount = _available_parameters(profiles,options,board.uncertainty[withheld]*1e6,2.0)
    support = (amount>0)&measured_region
    b = np.stack([one.buried_si for one in profiles])
    calibrated_signal = np.where(consistent,np.abs(b)*1e6,np.nan)
    median_signal = _extreme(calibrated_signal,consistent,"min")
    lower = _extreme(steps[:,None,None],consistent,"min")
    upper = _extreme(steps[:,None,None],consistent,"max")
    w_sigma = np.stack([one.model_error for one in profiles])
    min_error = _extreme(w_sigma,consistent,"min")
    chosen = np.argmin(np.where(consistent,w_sigma,np.inf),axis=0)
    native_rows,native_cols = np.indices(capture.shape)
    best_load = b[chosen,native_rows,native_cols]*1e6
    depth = steps[chosen]
    candidates = np.count_nonzero(nominal_fit,axis=0)
    spread = upper-lower
    hold = board.valid[withheld]&measured_region
    target = float_value(options.get("maximum_bounded_depth_width_um",.24),"Width needed to resolve layer depth",.001,5.)
    local = points(options.get("point",[capture.grid.width//2,capture.grid.height//2]),capture.shape)
    held_sigmas = np.stack([one.buried_sigma_uS for one in profiles])
    best_uncertainty = held_sigmas[chosen,native_rows,native_cols]
    resolved = support&(spread<=target)&(np.abs(best_load)>2*best_uncertainty)
    facts = {"frequency_ghz":frequency,"real_withheld_sweep_id":capture.sweeps[withheld],
             "qualified_original_witness_cells":int(hold.sum()),"layer_physically_compatible_cells":int(support.sum()),
             "depth_resolved_after_witness_cells":int(resolved.sum()),"maximum_resolved_width_um":target,
             "independent_depth_hypothesis_grid_um":steps.tolist(),"screening_length_um":length,
             "dedicated_original_command":"This local model uses a separate response shape for the buried layer and tests a held native lift.",
             "depth_limit_interpretation":"A compatible interval permits conditional error in layer loads. Narrow perceived depth also requires load distinctness from noise.",
             "original_point":[*local],"physical_point_um":list(capture.grid.point(*local)),
             "point_layer_trials":_range_rows(profiles,*local),
             "at_least_one_train_compatible_pixel_count":int(np.sum((candidates>0)&measured_region))}
    return Layered(resolved,hold,depth,lower,upper,best_load.real,best_load.imag/(2*np.pi*frequency),
                   amount,median_signal,min_error,support,facts)


def training_separation_table(capture, frequency, settings):
    steps,length,held = _grid(settings,capture)
    stack = materials.open_stack(capture,settings,frequency=frequency)
    position = points(settings.get("point",[capture.grid.width//2,capture.grid.height//2]),capture.shape)
    column,row = position
    first = stack.factor[:,row,column]
    visible = stack.valid[:,row,column]
    visible[held] = False
    if np.count_nonzero(visible)<3:
        raise InputError("There are too few measured lift stations at this selected original location.")
    rows = []
    for depth in steps:
        secondary = _candidate(stack,depth,length)[:,row,column]
        contracted = np.stack((first[visible],secondary[visible]),axis=1)
        singular = np.linalg.svd(contracted,compute_uv=False)
        rows.append({"depth_um":float(depth),"smaller_singular_scale":float(singular[-1]),
                     "ratio_to_first":float(singular[-1]/singular[0]),
                     "observed_sweeps":list(np.array(capture.sweeps)[visible])})
    return {"original_native_point":list(position),"witnessed_independence_candidates":rows,
            "separate_held_height":capture.sweeps[held]}
