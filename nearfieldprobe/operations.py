"""Normal native probe imaging operations and structured measurement receipts."""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from . import approach, calibration, drift, edges, films, guarded, impedance, inspection, materials, morphology, repeats, reporting, robustness, source_audit, spectra, zones
from .geometry import Box
from .layers import Analysis, Layer, Reason
from .native import InputError, object_value, points

ENGINE = "nearfieldprobe-native/1.0"


def metric(label, value, unit):
    return {"label":label,"value":value,"unit":unit}


def raster(identity, label, unit, values, valid=None, palette="sequential", limits=None,
           invalid=Reason.MISSING_FRAME):
    data = np.asarray(values,dtype=float)
    usable = np.isfinite(data)
    if valid is not None:
        usable &= np.asarray(valid,dtype=bool)
    if limits is None:
        present = data[usable]
        if present.size:
            lower,upper = [float(v) for v in np.quantile(present,[.02,.98])]
            if palette=="diverging":
                maximum = max(abs(lower),abs(upper),1e-8)
                lower,upper = -maximum,maximum
            if lower==upper:
                tolerance = max(abs(lower)*.02,1e-6)
                lower,upper = lower-tolerance,upper+tolerance
        else:
            lower,upper = 0.,1.
        limits = lower,upper
    return Layer.build(identity,label,unit,palette,data,np.where(usable,0,int(invalid)),limits)


def analyse_grid(capture, index, options, box, other):
    sweep = capture.sweep(options.get("sweep"))
    source,visible = capture.receive(index,sweep)
    selection = box.mask(capture.shape)
    valid = visible&selection
    X,Y = points(options.get("point",[capture.grid.width//2,capture.grid.height//2]),capture.shape)
    layers = (raster("receiver-amplitude","Original complex receiver magnitude","receiver ratio",np.abs(source),valid),
              raster("receiver-real","Original in-phase receiver","receiver ratio",source.real,valid,"diverging"),
              raster("receiver-imaginary","Original quadrature receiver","receiver ratio",source.imag,valid,"diverging"),
              raster("receiver-phase","Original receiver phase","rad",np.angle(source),valid,"phase",(-np.pi,np.pi)))
    summary = {"source_point":reporting.raw_point(capture,index,sweep,[X,Y]),"native_roi":box.as_list(),
               "original_frequency_ghz":capture.frequencies[index],"sweep":capture.sweeps[sweep],
               "recorded_rows":[capture.clock(sweep,r) for r in range(capture.grid.height)],
               "primary_metric":metric("Original supported receiver cells",int(valid.sum()),"cells")}
    return layers,summary


def analyse_port(capture, index, options, box, other):
    result = calibration.fit(capture,index,options)
    limit = calibration.witness_limit(options)
    sweep = capture.sweep(options.get("sweep"))
    primary, supported = capture.receive(index,sweep)
    verified = calibration.require_witness(capture,result,options)
    estimate, kept = result.correct(primary)
    valid = supported&kept&box.mask(capture.shape)
    raw_shift = estimate-primary
    layers = (raster("raw-calibrated-distance","Applied complex reference-plane correction","reflection magnitude",
                     np.abs(raw_shift),valid),
              raster("corrected-real","Calibrated in-phase reflection","reflection ratio",estimate.real,valid,"diverging"),
              raster("corrected-imaginary","Calibrated quadrature reflection","reflection ratio",estimate.imag,valid,"diverging"))
    facts = result.public(limit)
    facts["leave_one_observed_terminal_out"] = calibration.calibration_cross_checks(capture,index,options) if len(result.training)>3 else []
    maximum = max(row["absolute_gamma_error"] for row in verified)
    facts["primary_metric"] = metric("Worst independent termination error",maximum,"Γ")
    return layers,facts


def analyse_gap(capture, index, options, box, other):
    gap, kept, fine, coarse, n = approach.gap_envelope(capture,options)
    area = box.mask(capture.shape)
    altitude = capture.array("height")
    height_mask = capture.array("height_support")
    sweep = capture.sweep(options.get("sweep"))
    combination = kept[sweep]&area
    layers = (raster("native-gap","Actual tip-surface gap","µm",gap[sweep],combination),
              raster("native-height","Independent contact-height image","µm",altitude,height_mask&area),
              raster("registered-lift","Original actuator readout","µm",capture.array("lift")[sweep],height_mask&area),
              raster("minimum-gap","Smallest supported original approach","µm",fine,(n>0)&area),
              raster("maximum-gap","Farthest supported original approach","µm",coarse,(n>0)&area),
              raster("gap-support-count","Physical gap observations","sweeps",n,area,"zones",(0,capture.count)))
    independent_rows = approach.independent_gap_checks(capture,gap,kept&area,options)
    datum_values = gap[sweep][combination]
    return layers,{"native_roi":box.as_list(),"sweep":capture.sweeps[sweep],"independent_stage_checks":independent_rows,
                   "primary_metric":metric("Median measured original gap",float(np.median(datum_values)) if len(datum_values) else None,"µm")}


def analyse_material(capture, index, options, box, other):
    recovered = materials.recover(capture,options,frequency=capture.frequencies[index])
    inside = box.mask(capture.shape)
    valid = recovered.support&recovered.physical_passive&recovered.consistency&inside
    layers = (raster("material-capacitance","Distance-corrected local capacitance","fF",recovered.capacitance_ff,valid),
              raster("material-conductance","Distance-corrected local conductance","µS",recovered.conductance_us,valid,"diverging"),
              raster("admitted-lift-count","Number of raw approach observations","sweeps",recovered.count,inside,"zones",(0,capture.count)),
              raster("component-uncertainty","Conditional conductance uncertainty","µS",recovered.sigma_us,valid),
              raster("joint-lift-residual","Observed departure from common recovered load","µS",recovered.residual_us,inside&recovered.support))
    facts = recovered.public(inside)
    where = points(options.get("point",[capture.grid.width//2,capture.grid.height//2]),capture.shape)
    facts["actual_point_sweeps"] = materials.trace_lift(recovered.original,*where)
    facts["primary_metric"] = metric("Median local capacitance",facts["capacitance_median_fF"],"fF")
    return layers,facts


def analyse_coupling(capture, index, options, box, other):
    model = calibration.fit(capture,index,options)
    calibration.require_witness(capture,model,options)
    tip = approach.fit(capture,index,model,options)
    distance,available,_,_,_ = approach.gap_envelope(capture,options)
    sweep = capture.sweep(options.get("sweep"))
    inside = box.mask(capture.shape)
    selected = tip.supported(distance[sweep]) & available[sweep] & inside
    expected = tip.factor(distance[sweep])
    steepness = tip.gradient(distance[sweep])
    local = points(options.get("point",[capture.grid.width//2,capture.grid.height//2]),capture.shape)
    rows = tip.public()
    rows["raw_local_lift_evidence"] = materials.trace_lift(materials.open_stack(capture,options),*local)
    layers = (raster("approach-response","Calibrated physical coupling factor","fraction",expected,selected),
              raster("approach-gradient","Sensitivity of electrical gain to gap","/µm",steepness,selected,"diverging"),
              raster("approach-qualification","Gap inside material calibration","class",selected,inside,"zones",(0,1)))
    rows["primary_metric"] = metric("Apparent approach decay length",tip.decay_um,"µm")
    return layers,rows


def analyse_decomposition(capture, index, options, box, other):
    response = morphology.decompose(capture,capture.frequencies[index],box,options)
    valid = response.geometry_supported
    material = response.support
    derived = response.material_excess*1e6
    layers = (
        raster("unseparated-response","Observed signal relative to uniform coupon at nominal gap","µS",
               np.abs(response.actual_response)*1e6,valid),
        raster("false-relief-contrast","Expected response from gap alone","µS",np.abs(response.contrast_geom)*1e6,valid),
        raster("residual-loading","Measured response after local relief removal","µS",
               np.abs(response.material_response)*1e6,valid),
        raster("signed-material-excess","Local conductance versus independent uniform panel","µS",derived.real,material,"diverging"),
        raster("signed-susceptance-excess","Local susceptance versus independent uniform panel","µS",derived.imag,material,"diverging"),
        raster("strong-material-evidence","Independent material contrast exceeds conditional uncertainty","class",
               response.lifted_proof,material,"zones",(0,1)))
    location = points(options.get("point",[capture.grid.width//2,capture.grid.height//2]),capture.shape)
    response.report["local_supported_gap_neighborhood"] = morphology.site_crossing(capture,capture.frequencies[index],*location,options)
    value = response.report["spatial_load_excess_cells"]
    return layers,response.report|{"primary_metric":metric("Original cells with contrasted material load",value,"cells")}


def analyse_spectral(capture, index, options, box, other):
    result = spectra.compare(capture,options)
    inside = box.mask(capture.shape)
    common = inside & result.joint_support
    preferred = common & result.better_on_hold
    valid_span = inside & result.observed.native[0] & result.observed.native[-1]
    layers = (
        raster("held-simple-residual","Independent frequency prediction error for constant C/G","µS",
               result.ordinary_hold_error,common),
        raster("held-dispersive-residual","Independent prediction error for dispersive C/G","µS",
               result.relaxation_hold_error,common),
        raster("selected-relaxation-time","Relaxation where the withheld test improved","ns",result.relaxation.tau_ns,preferred),
        raster("observed-g-change","Loss change across measured frequency interval","µS",result.observed_loss_delta,
               valid_span,"diverging"),
        raster("observed-c-change","Capacitance change across measured frequency interval","fF",
               result.observed_capacitance_delta,valid_span,"diverging"),
        raster("dispersive-support","Supported passive dispersion departure","class",preferred,common,"zones",(0,1)))
    place = points(options.get("point",[capture.grid.width//2,capture.grid.height//2]),capture.shape)
    facts = result.public(inside)
    facts["original_frequency_profile"] = result.observed.observe(*place)
    facts["primary_metric"] = metric("Cells with verified distinct dispersion",
                                     facts["relaxation_qualifies_distinct_prediction_cells"],"cells")
    return layers,facts


def analyse_held_sweep(capture, index, options, box, other):
    chosen,held,exposed,passes,error,expected = materials.held_plane(capture,options)
    area = box.mask(capture.shape)
    shared = area&exposed
    report = {"witness_sweep":capture.sweeps[held],"witness_actual_rows":[capture.clock(held,r)
              for r in range(capture.grid.height)],"shared_witness_pixels":int(shared.sum()),
              "missing_witness":int(np.sum(area&chosen.support&~exposed)),
              "refuted_witness_pixels":int(np.sum(shared&~passes)),
              "local_material":chosen.public(area),
              "method":"Fit remaining measured lifts and forward-predict the held independent scanner sweep."}
    layers = (raster("held-sweep-residual","Independent receiver-equivalent error","µS",error,shared),
              raster("held-sweep-scale","Combined conditional error in the held sweep","µS",expected,shared),
              raster("held-sweep-accept","Independent lift supports local material response","class",passes,
                     shared,"zones",(0,1)),
              raster("held-sweep-native","Original available held-lift evidence","class",shared,area,"zones",(0,1)))
    return layers,report|{"primary_metric":metric("Independent lift supporting recovered material",
                                                   int(np.sum(shared&passes)),"cells")}


def analyse_edge(capture, index, options, box, other):
    result = edges.measure(capture,capture.frequencies[index],box,options)
    stored = result.sites
    unit = "fF/µm" if result.facts["electrical_quantity"]=="capacitance" else "µS/µm"
    layers = (raster("electrical-derivative","Local electrical derivative with original support",unit,
                     result.electrical_gradient,result.gradient_support,"diverging"),
              raster("geometry-derivative","Independent surface derivative","µm/µm",result.geometric_gradient,
                     result.gradient_support,"diverging"),
              raster("electrical-ridge","Observed native electrical boundary","class",result.ridge,box.mask(capture.shape),
                     "zones",(0,1)),
              raster("edge-transition-width","Physical 10–90% boundary width","µm",result.width,stored),
              raster("edge-excess-pass","Observed departure from electrical plateaus","fraction",result.overshoot,stored))
    return layers,result.facts|{"primary_metric":metric("Local edge width",
                                                         result.facts["median_edge_width_um"],"µm")}


def analyse_return(capture, index, options, box, other):
    result = repeats.compare(capture,other,capture.frequencies[index],box,options)
    area = box.mask(capture.shape)
    disposition = np.where(result.within,1,np.where(result.physical_change,2,np.where(result.uncertainty_limited,3,0)))
    keep = result.shared
    layers = (raster("return-conductance","Independent conductance change","µS",result.delta_g,keep,"diverging"),
              raster("return-capacitance","Independent capacitance change","fF",result.delta_c,keep,"diverging"),
              raster("return-decision","No point / within / deviated / uncertain","class",disposition,area,"zones",(0,3)),
              raster("return-conductance-sigma","Combined conductance uncertainty","µS",result.sigma_g,keep),
              raster("return-capacitance-sigma","Combined capacitance uncertainty","fF",result.sigma_c,keep),
              raster("return-fiducials","Paired physical landmark coverage","class",result.registration.landmark_support,
                     area,"zones",(0,1)))
    local = points(options.get("point",[capture.grid.width//2,capture.grid.height//2]),capture.shape)
    facts = result.facts|{"requested_original_site_read":repeats.use_point(result,*local)}
    return layers,facts|{"primary_metric":metric("Independent material points within both limits",int(result.within.sum()),"cells")}


def analyse_layered(capture, index, options, box, other):
    f = capture.frequencies[index]
    result = films.analyse(capture,f,box,options)
    compatible = result.raw_supported
    layers = (raster("layer-depth-choice","Best matching physical depth on the held lift","µm",result.identified_depth,compatible),
              raster("layer-low-depth","Lower supported film depth","µm",result.range_low,compatible),
              raster("layer-high-depth","Upper supported film depth","µm",result.range_high,compatible),
              raster("unresolved-depth-width","Width of remaining layer-depth hypotheses","µm",
                     result.range_high-result.range_low,compatible),
              raster("layer-recovered-conductance","Recovered load at best buried hypothesis","µS",
                     result.buried_conductance,compatible,"diverging"),
              raster("layer-witness-error","Independent held sweep error","µS",result.witness_prediction_error,compatible),
              raster("layer-certainty","Buried depth bounded by the specified interval","class",
                     result.qualified,result.independent_supported,"zones",(0,1)))
    report = result.facts|films.training_separation_table(capture,f,options)
    return layers,report|{"primary_metric":metric("Compatible independent buried-layer sites",int(compatible.sum()),"cells")}


def analyse_travel(capture, index, options, box, other):
    result = morphology.row_travel(capture,capture.frequencies[index],box,options)
    allowed = result.present
    layers = (raster("travel-load-difference","Corrected change between actual sweep directions","µS",
                     np.abs(result.comparison),allowed),
              raster("travel-geometry","Independently observed local relief gradient","µm/µm",
                     result.relief,result.abrupt|result.gradual),
              raster("travel-residual-departure","Two actual directions disagree","class",result.return_drift,allowed,
                     "zones",(0,1)))
    return layers,result.report|{"primary_metric":metric("Observed travel disagreement cells",
                                                         result.report["beyond_travel_residual_limit"],"cells")}


def analyse_material_islands(capture, index, options, box, other):
    own = materials.recover(capture,options,frequency=capture.frequencies[index])
    result = edges.isolated_regions(own,box.mask(capture.shape),options)
    signatures = result.components
    layers = (raster("accepted-conducting-islands","Physically supported conductive regions","component",
                     signatures,result.support,"zones",(0,max(1,int(signatures.max())))),
              raster("control-conductance-difference","Electrical departure from uniform coupon","µS",
                     result.deviation,result.support,"diverging"),
              raster("observed-conducting-excess","Native cells meeting the material contrast limit","class",
                     result.detected,result.support,"zones",(0,1)))
    return layers,result.report|{"primary_metric":metric("Qualified independent conducting areas",
                                                          len(result.report["accepted_regions"]),"regions")}


def analyse_height_return(capture, index, options, box, other):
    result = repeats.observed_height_change(capture,other,box,options)
    layers = (raster("height-return-change","Actual same-datum surface change","µm",result.envelope_um,
                     result.stable_landmark_area,"diverging"),
              raster("height-return-match","Within the declared physical height tolerance","class",result.accepted,
                     result.stable_landmark_area,"zones",(0,1)))
    return layers,{"physical_scan_strips":list(result.records),
                   "primary_metric":metric("Original surface cells within independent height tolerance",
                                           int(result.accepted.sum()),"cells")}


def row_track(values, capture):
    array = np.asarray(values,dtype=float)
    if array.size<1:
        array = np.array([np.nan])
    height = min(capture.grid.height,6)
    track = np.tile(array,(height,1))
    return track,np.isfinite(track)


def analyse_reference_transfer(capture, index, options, box, other):
    rows,report = drift.cable_witness(capture,other,options)
    fields = []
    for key,title,unit in (
        ("reused_model_hold_error_gamma","Old calibration on independent terminations","Γ"),
        ("new_model_hold_error_gamma","Refreshed calibration on withheld terminations","Γ"),
        ("complex_tracking_phase_rad","Complex tracking drift in original frequency order","rad"),
        ("amplitude_tracking_ratio","Tracking gain ratio in original frequency order","ratio")):
        plane, keep = row_track([row[key] for row in rows],capture)
        fields.append(raster(key.replace("_","-"),title,unit,plane,keep))
    report["frequency_column_calibration_ghz"] = [one["frequency_ghz"] for one in rows]
    tracks = report["common_frequencies_with_old_plane_witness"]
    return tuple(fields),report|{"primary_metric":metric("Retained independently qualified calibration frequencies",len(tracks),"frequencies")}


def _scanned_check(capture, index, options, box, other, paired):
    report, maps = inspection.analyse(capture,other,capture.frequencies[index],options,box,paired)
    values = np.asarray(maps["main"])
    valid = np.asarray(maps["support"],dtype=bool)&np.isfinite(values)
    fields = [raster("scanner-check-image",report["scanner_check"],"normalized",values,valid)]
    radio = report["normalization_for_display_and_thresholds"]
    plane = report["source_observed_quantity"]
    if not paired and plane=="electrical" and options.get("check","uniform-panel")!="directional-response":
        report["normalised_reference_note"] = "Convert normalized recovered load back to original units with the provided origin and span where the report describes the input."
    for name,measure in maps.items():
        if name in ("main","support") or not isinstance(measure,np.ndarray) or values.shape!=measure.shape:
            continue
        if measure.dtype==bool:
            layer = raster(name.replace("_","-"),name.replace("_"," ").capitalize(),"class",measure,
                           box.mask(capture.shape),"zones",(0,1))
        elif name in ("weights","warp_support"):
            layer = raster(name.replace("_","-"),name.replace("_"," ").capitalize(),"fraction",measure)
        else:
            layer = raster(name.replace("_","-"),name.replace("_"," ").capitalize(),"normalized",measure)
        fields.append(layer)
    note = options.get("diagnostic_source","relief" if plane=="geometry" else "capacitance")
    report["original_quantity_units"] = "µm" if plane=="geometry" else "µS" if note=="conductance" else "fF"
    report["output_normalization_applied"] = radio["span"]>0
    return tuple(fields),report|{"primary_metric":metric("Supported scanner diagnostic cells",int(valid.sum()),"cells")}


def analyse_scanned_check(capture, index, options, box, other):
    return _scanned_check(capture,index,options,box,other,False)


def analyse_paired_scan_check(capture, index, options, box, other):
    return _scanned_check(capture,index,options,box,other,True)


def analyse_robustness(capture, index, options, box, other):
    result = robustness.read(capture,capture.frequencies[index],box,options)
    keep = result.valid
    bounds = (
        ("conductance-systematic-bounds","Span across declared receiver and gap cases","µS",result.g_high-result.g_low,keep),
        ("capacitance-systematic-bounds","Capacitance span across declared cases","fF",result.c_high-result.c_low,keep),
        ("conductance-lower","Lowest conditional conductance","µS",result.g_low,keep),
        ("capacitance-lower","Lowest conditional capacitance","fF",result.c_low,keep),
        ("uncertainty-adjusted-span","Combined declared shift relative to limits","ratio",result.variability,keep))
    layers = [raster(*one) for one in bounds]
    layers.append(raster("stable-across-declared-cases","Meets both conditional spans","class",result.resolved,keep,"zones",(0,1)))
    layers.append(raster("largest-systematic-shift","Index of case inducing largest change","class",result.worst_scene,
                         keep,"zones",(0,7)))
    report = result.facts
    return tuple(layers),report|{"primary_metric":metric("Native material points stable in all cases",int(result.resolved.sum()),"cells")}


def analyse_approach_blocks(capture, index, options, box, other):
    g,c,density,qualified,report = robustness.moment_blocks(capture,capture.frequencies[index],options)
    visible = box.mask(capture.shape)&qualified
    fields = (raster("separate-gap-conductance","High minus low approach block conductance","µS",g,visible,"diverging"),
              raster("separate-gap-capacitance","High minus low approach block capacitance","fF",c,visible,"diverging"),
              raster("separate-gap-distance","Joint electrical difference relative to estimated noise","ratio",density,visible))
    return fields,report|{"primary_metric":metric("Points observed in both approaches",int(visible.sum()),"cells")}


def analyse_area_bounds(capture, index, options, box, other):
    layers,territory,facts = zones.analyse(capture,capture.frequencies[index],box,options)
    names = (
        ("proved-area","Definite simultaneous electrical lower limits"),
        ("excluded-area","Definitively below at least one electrical limit"),
        ("conditional-area","Intervals include the electrical bound"),
        ("unknown-area","No local numerical original support"))
    result = tuple(raster(layer,title,"class",data,territory,"zones",(0,1))
                   for (layer,title),data in zip(names,layers))
    count = sum(site["classification"]=="proved" for site in facts["material_area_witnesses"])
    return result,facts|{"primary_metric":metric("Areas meeting both material lower limits",count,"areas")}


def analyse_area_return(capture, index, options, box, other):
    detail,common,territory,report = zones.compare(capture,other,capture.frequencies[index],box,options)
    qualified,count = zones.largest_measured_island(detail,common,options)
    result = (raster("certain-area-change","A native physical limit crossed between visits","class",detail,territory,"zones",(0,1)),
              raster("supported-return-regions","Adequate contiguous area with confirmed change","class",
                     qualified,territory,"zones",(0,1)),
              raster("common-visit-window","Shared observed material evaluation cells","class",common,territory,"zones",(0,1)))
    return result,report|{"primary_metric":metric("Largest contiguous confirmed change",count,"cells")}


def analyse_scanner_timing(capture, index, options, box, other):
    elapsed,step,qualified,status,area,report = source_audit.row_timing(capture,index,box,options)
    layers = (raster("original-row-clock","Actual elapsed time across scanned rows","s",elapsed,area),
              raster("physical-trajectory-step","Increment along true acquisition order","µm",step,area,"diverging"),
              raster("receiver-native-state","No original / supported / receiver overflow","class",status,area,"zones",(0,2)),
              raster("clock-adjusted-row-support","Observed rows within physical time interval","class",qualified,area,"zones",(0,1)))
    value = report["original_common_clock_height_cells"]
    return layers,report|{"primary_metric":metric("Physical sites backed by receiver and a valid row clock",value,"cells")}


def analyse_travel_support(capture, index, options, box, other):
    (before,after),joint,report = source_audit.multi_scan_coverage(capture,index,options,box)
    area = box.mask(capture.shape)
    layers = (raster("forward-observed-lifts","Native supports on forward travel","sweeps",before,area,"zones",(0,capture.count)),
              raster("reverse-observed-lifts","Native supports on reverse travel","sweeps",after,area,"zones",(0,capture.count)),
              raster("shared-travel-support","Physical agreement of acquired coverage only","class",joint,area,"zones",(0,1)))
    return layers,report|{"primary_metric":metric("Native physical sites observed in both travel directions",int(joint.sum()),"cells")}


def analyse_impedance(capture, index, options, box, other):
    inside = box.mask(capture.shape)
    data,count,report = impedance.view(capture,options,capture.frequencies[index],inside)
    observed = inside&data.support
    layers = (raster("series-resistance","Measured equivalent series resistance","Ω",data.reciprocal.real,observed),
              raster("series-reactance","Measured equivalent series reactance","Ω",data.reciprocal.imag,observed,"diverging"),
              raster("relative-loss","Parallel loss tangent G/B","ratio",data.parallel_loss,observed&data.capacitive),
              raster("series-capacitance","Equivalent series capacitance","fF",data.series_fF,observed&data.capacitive),
              raster("impedance-propagated-width","Conservative reciprocal width","Ω",data.sigma_ohm,observed),
              raster("frequency-invertible-count","Physically qualified frequency reciprocals","bands",count,inside,
                     "zones",(0,len(capture.frequencies))))
    return layers,report|{"primary_metric":metric("Median equivalent series resistance",
                                                 report["series_resistance_median_ohm"],"Ω")}


def analyse_loss_growth(capture, index, options, box, other):
    inside = box.mask(capture.shape)
    result = impedance.loss_growth(capture,options,inside)
    layers = (raster("conductance-slope","Signed conductance slope in the actual band","µS/GHz",
                     result.slope_loss,result.support,"diverging"),
              raster("conductance-slope-interval","Conditional conductance slope error","µS/GHz",
                     result.error_bound,result.support),
              raster("conductance-trend-fit","RMS from line across measured loss","µS",result.model_std,result.support),
              raster("qualified-trend","Supported positive or negative loss trend","class",
                     result.measurable,result.support,"zones",(0,1)),
              raster("observed-frequency-span","Distinct independently calibrated span","GHz",
                     result.frequency_span,inside&(result.included>0)))
    details = result.facts
    return layers,details|{"primary_metric":metric("Native points with supported loss slope",
                                                  details["native_increasing_loss_slope"]+details["native_decreasing_loss_slope"],"cells")}


def _jsonable(value):
    """Convert numpy scalars/arrays and nested containers to JSON-ready data."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.generic,)):
        return value.item()
    return value


def analyse_guarded_pair(capture, index, options, box, other):
    """Guarded two-branch joint solve + shared complex-k domain (work card)."""
    card = guarded.load_card(options.get("work_card_path")) if options.get("work_card_path") else guarded.DEFAULT_CARD
    receipt, domain, zone_fits = guarded.analyze_guard_pair(
        capture, other, card=card,
        bootstrap=int(options.get("bootstrap", 0) or 0),
        signed_zone=options.get("signed_zone"),
        selected_k=options.get("selected_k"),
        pair_label=options.get("label"))
    rg_max = card["bridge"]["maximum_fraction_of_raw_fixture_branch_remaining"]
    rm_min = card["bridge"]["minimum_fraction_of_raw_material_relaxation_remaining"]
    rg_surfaces = {z: np.asarray(domain["per_zone"][z]["guard_residual_fraction"]) for z in guarded.ZONE_ORDER}
    rm_surfaces = {z: np.asarray(domain["per_zone"][z]["material_retention_fraction"]) for z in guarded.ZONE_ORDER}
    rg_worst = np.maximum(rg_surfaces["left"], rg_surfaces["right"])
    rm_worst = np.minimum(rm_surfaces["left"], rm_surfaces["right"])
    shared = np.asarray(domain["all_zones_deliverable"], dtype=bool)
    zone_map = np.zeros(capture.shape, dtype=float)
    zone_valid = np.zeros(capture.shape, dtype=bool)
    for code, z in enumerate(guarded.ZONE_ORDER, start=1):
        mask = guarded.zone_mask(capture.shape, z)
        zone_map[mask] = code
        zone_valid |= mask
    layers = (
        raster("guarded-k-guard-residual-worst",
               "Shared-k worst-zone guard residual fraction (4% limit)", "fraction",
               rg_worst, np.ones_like(rg_worst, dtype=bool), "sequential"),
        raster("guarded-k-material-retention-worst",
               "Shared-k worst-zone material relaxation retention (10% floor)", "fraction",
               rm_worst, np.ones_like(rm_worst, dtype=bool), "sequential"),
        raster("guarded-k-shared-feasible",
               "Grid k passing both zones (guard<=4% and material>=10%)", "class",
               shared.astype(float), np.ones_like(shared, dtype=bool), "zones", (0, 1)),
        raster("guarded-workcard-zones",
               "Work-card left/right assessment zones on the native raster", "zone",
               zone_map, zone_valid, "zones", (0, 2)),
    )
    facts = _jsonable(receipt)
    facts["domain_grid_axes"] = {"real_count": len(domain["grid_real"]),
                                 "imag_count": len(domain["grid_imag"]),
                                 "real_values": domain["grid_real"],
                                 "imag_values": domain["grid_imag"]}
    facts["thresholds"] = {"guard_residual_max_fraction": rg_max,
                          "material_retention_min_fraction": rm_min}
    signed = receipt.get("signoff")
    primary = metric("Shared-k grid points passing both zones",
                     domain["counts"]["shared_all_zones_pass"], "grid points")
    facts["primary_metric"] = primary
    if signed:
        facts["primary_metric"] = metric(
            f"Signed zone {signed['signed_zone']} writable k",
            f"[{signed['writable_k'][0]:.2f}, {signed['writable_k'][1]:.2f}]", "complex")
    return layers, facts


def analyse_rated_bias(capture, index, options, box, other):
    """Rated-bias repeatability pairing on the package's own calibration/lift."""
    card = guarded.load_card(options.get("work_card_path")) if options.get("work_card_path") else guarded.DEFAULT_CARD
    zones = options.get("zones") or ["left", "right"]
    primary_zone = options.get("zone", "left")
    checks = {}
    primary_result = None
    for zone in zones:
        result = guarded.rated_bias_check(capture, zone=zone, card=card)
        checks[zone] = result
        if zone == primary_zone:
            primary_result = result
    if primary_result is None:
        primary_result = checks[zones[0]]
    delta = primary_result["delta_grid_uS"]
    pair_mask = primary_result["pair_mask"]
    layers = (
        raster("rated-5ghz-delta-g",
               "Rated falling-minus-rising 5 GHz conductance change at paired origins",
               "µS", delta, pair_mask, "diverging", (-6.0, 6.0)),
        raster("rated-paired-origins",
               "Origins paired on the same measured gap with own support", "class",
               pair_mask.astype(float), guarded.zone_mask(capture.shape, primary_zone),
               "zones", (0, 1)),
    )
    facts = {"engine": guarded.ENGINE, "package": capture.info.get("title"),
             "primary_zone": primary_zone,
             "rated_checks": {z: _jsonable({k: v for k, v in r.items()
                                            if k not in ("pair_mask", "delta_grid_uS")})
                              for z, r in checks.items()},
             "workcard_receipt": card["receipt"]}
    med = primary_result.get("signed_delta_median_uS")
    facts["primary_metric"] = metric(
        f"Paired median 5 GHz conductance difference ({primary_zone})",
        med if med is not None else None, "µS")
    facts["decision"] = primary_result.get("decision")
    facts["status"] = primary_result.get("status")
    return layers, facts


@dataclass(frozen=True)
class Operation:
    name: str
    family: str
    run: object
    helps: str
    pair: bool = False


CORE = ("receiver","port","gap","approach","material","separate-relief","dispersion","held-lift","edge","return")

BASE = {
    "receiver":Operation("Original complex receiver","Source",analyse_grid,"Trace an observed I/Q code and row clock."),
    "port":Operation("One-port reference-plane correction","Source",analyse_port,"Recover Γ from observed terminations and the independent verification load."),
    "gap":Operation("Measured gap and height","Probe",analyse_gap,"Read the original tip-to-surface gap in µm at each site."),
    "material":Operation("Local capacitance and conductance","Material",analyse_material,"Recover two material quantities from actual multi-height receiver data."),
    "approach":Operation("Probe approach calibration","Probe",analyse_coupling,"Measure local field coupling from a physical gap ladder and independent control."),
    "separate-relief":Operation("Separate relief from material","Material",analyse_decomposition,"Use the monitored gap and a uniform physical coupon."),
    "dispersion":Operation("Frequency dispersion with a held observation","Material",analyse_spectral,"Compare passive material laws using a frequency left outside the fit."),
    "held-lift":Operation("Independent lift reproduction","Verify",analyse_held_sweep,"Predict the material receiver response at a withheld measured height."),
    "edge":Operation("Physical electrical boundary","Material",analyse_edge,"Measure supported 10–90% edge profiles separately from topography."),
    "return":Operation("Independent material return","Verify",analyse_return,"Compare each visit on a physically witnessed exact grid.",True),
    "layered":Operation("Buried loading profile","Material",analyse_layered,"Estimate separate surface and buried responses with true height probes."),
    "travel":Operation("Forward and reverse sweep consistency","Verify",analyse_travel,"Use actual row clock and independent height to locate a directional deviation."),
    "regions":Operation("Connected conductance regions","Material",analyse_material_islands,"Measure conductive regions relative to the independently marked uniform patch."),
    "height-return":Operation("Independent height return","Verify",analyse_height_return,"Measure height on physically common original samples.",True),
    "port-transfer":Operation("Reuse or refresh a reference plane","Verify",analyse_reference_transfer,"Independently retest old and fresh calibration on actual standards.",True),
    "source-quality":Operation("Physical scanner field quality","Probe",analyse_scanned_check,"Audit actual relief, electrical reference spread, pitch and support."),
    "paired-quality":Operation("Witnessed scanner field registration","Verify",analyse_paired_scan_check,"Use measured scalar fields and real fiducials to compare a separate visit.",True),
    "condition-envelope":Operation("Declared material robustness","Material",analyse_robustness,"Re-evaluate original gap and receiver measurements over declared physical cases."),
    "approach-blocks":Operation("Disjoint physical approach blocks","Verify",analyse_approach_blocks,"Compare localized material recovered separately from disjoint near and far lifts."),
    "electrical-area":Operation("Physical electrical area bounds","Material",analyse_area_bounds,"Use supported lower bounds for capacitance and conductance on the registered scan."),
    "area-return":Operation("Independent material area return","Verify",analyse_area_return,"Check actual physical electrical qualification across two independent scans.",True),
    "scanner-clock":Operation("Observed physical row travel","Source",analyse_scanner_timing,"Audit actual clock intervals and original receiver and height support."),
    "travel-support":Operation("Forward and reverse physical coverage","Source",analyse_travel_support,"Measure flags available under both recorded scanning directions."),
    "impedance":Operation("Equivalent local series impedance","Material",analyse_impedance,"Compute conditional Z and capacitive loss from supported local native admittance."),
    "loss-slope":Operation("Native conductance change across frequency","Material",analyse_loss_growth,"Measure a signed conductance slope jointly with the actual supported band."),
    "guarded-pair":Operation("Guarded two-branch spectrum and shared bridge kernel","Material",analyse_guarded_pair,"Jointly solve the shared material and guard branches from two angle-separated original passes with each pass calibration, lifts and support; map the writable complex-k domain and recheck registered coefficients.",True),
    "rated-bias":Operation("Rated bias repeatability pairing","Verify",analyse_rated_bias,"Pair the low/high bias approaches on the same measured gap in the signed zone and read the own-calibrated 5 GHz conductance median change."),
}
OPERATIONS = MappingProxyType(BASE)


def public_operations():
    return [{"id":code,"title":op.name,"group":op.family,"hint":op.helps,"pair":op.pair,"core":code in CORE}
            for code,op in OPERATIONS.items()]


def measure(operation, capture, options, other=None):
    settings = object_value(options,"Measurement settings")
    op = OPERATIONS.get(operation)
    if op is None:
        raise InputError("Choose a supported probe measurement.")
    if op.pair and other is None:
        raise InputError("Choose a separately recorded comparison observation.")
    if not op.pair and other is not None:
        raise InputError("This operation reads a single raw observation.")
    index = capture.frequency(settings.get("frequency_ghz"))
    box = Box.parse(settings.get("roi"),capture.shape)
    layers, facts = op.run(capture,index,settings,box,other)
    selected = (capture,other) if other is not None else (capture,)
    facts["acquisition_provenance"] = [v.public() for v in selected]
    return Analysis(operation,ENGINE,tuple(v.input_hash for v in selected),settings,facts,layers)
