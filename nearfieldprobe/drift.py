"""Determine whether an independent visit can reuse its earlier reference plane."""

from dataclasses import dataclass

import numpy as np

from . import calibration
from .native import InputError, complex_parts, float_value


def _distance(a,b):
    return float(abs(a-b))


@dataclass(frozen=True)
class StandardPair:
    frequency: float
    label: str
    expected_gamma: complex
    first_receiver: complex
    current_receiver: complex
    cross_error: float
    new_error: float
    first_error: float
    original_repeats: int
    return_repeats: int
    held: bool

    def public(self, bound):
        return {"frequency_ghz":self.frequency,"reference_label":self.label,
                "certificate_gamma":complex_parts(self.expected_gamma),
                "original_receiver":complex_parts(self.first_receiver),
                "independent_return_receiver":complex_parts(self.current_receiver),
                "absolute_error_using_old_plane":self.cross_error,
                "absolute_error_using_current_plane":self.new_error,
                "fresh_calibration_original_error":self.first_error,
                "first_observed_repeats":self.original_repeats,"return_observed_repeats":self.return_repeats,
                "is_independent_terminal":self.held,
                "accepted_using_old_plane":self.cross_error<=bound,
                "accepted_using_current_plane":self.new_error<=bound}


@dataclass(frozen=True)
class FrequencyTerms:
    frequency: float
    previous: object
    current: object
    references: tuple[StandardPair,...]
    unmatched: tuple[str,...]
    max_match_error: float

    def held(self):
        return tuple(record for record in self.references if record.held)

    def gain_change(self):
        return float(np.abs(self.current.tracking/self.previous.tracking))

    def phase_change(self):
        return float(np.angle(self.current.tracking/self.previous.tracking))

    def public(self, tolerance):
        disposition = self.held()
        return {"frequency_ghz":self.frequency,"directivity_drift_gamma":_distance(self.previous.direction,self.current.direction),
                "source_match_drift_gamma":_distance(self.previous.source_match,self.current.source_match),
                "reflection_tracking_drift_ratio":self.gain_change(),
                "reflection_tracking_delta_rad":self.phase_change(),"paired_reference_rows":[pair.public(tolerance) for pair in self.references],
                "unmatched_terminal_ids":list(self.unmatched),"declared_certificate_value_allowance":self.max_match_error,
                "disposition_external_witness_passes_previous_calibration":bool(disposition) and all(one.cross_error<=tolerance for one in disposition),
                "disposition_external_witness_passes_current_calibration":bool(disposition) and all(one.new_error<=tolerance for one in disposition)}


def _absolute_gamma_estimate(port, raw):
    value, valid = port.correct(raw)
    if not bool(valid):
        raise InputError("A terminal has an unstable corrected reflection.")
    return complex(value)


def _rows(older, newer, one, two, hz, limit):
    original = {source.label:source for source in (*one.training,*one.witnesses)}
    later = {source.label:source for source in (*two.training,*two.witnesses)}
    names = sorted(original.keys()|later.keys())
    accepted = []
    excluded = []
    for label in names:
        past = original.get(label)
        current = later.get(label)
        if past is None or current is None:
            excluded.append(f"{label} missing at one visit")
            continue
        if past.held!=current.held or abs(past.expected-current.expected)>limit:
            excluded.append(f"{label} certificate or independent role changed")
            continue
        original_plane = _absolute_gamma_estimate(one,past.raw)
        retimed_plane = _absolute_gamma_estimate(two,current.raw)
        imported_plane = _absolute_gamma_estimate(one,current.raw)
        accepted.append(StandardPair(hz,label,past.expected,past.raw,current.raw,
                                    _distance(imported_plane,current.expected),
                                    _distance(retimed_plane,current.expected),
                                    _distance(original_plane,past.expected),past.count,current.count,past.held))
    return tuple(accepted),tuple(excluded)


def compare(original, returning, settings):
    if original.input_hash==returning.input_hash:
        raise InputError("Certificate transfer needs another independently recorded scan export.")
    if abs(original.info["impedance_ohm"]-returning.info["impedance_ohm"])>1e-4:
        raise InputError("Retesting the same calibration plane needs the same registered reference impedance.")
    limit = float_value(settings.get("maximum_certificate_match",.00075),"Maximum certificate value match",.0000001,.2)
    accept = float_value(settings.get("maximum_plane_transfer_error",.0012),"Acceptance for a transferred termination",1e-7,.1)
    independent = sorted(set(original.frequencies) & set(returning.frequencies))
    if not independent:
        raise InputError("The two instrument visits have no common actual frequency standards.")
    gathered = []
    skipped = []
    for frequency in independent:
        try:
            left = calibration.fit(original,original.frequency(frequency),settings)
            right = calibration.fit(returning,returning.frequency(frequency),settings)
            terminal,excluded = _rows(original,returning,left,right,frequency,limit)
        except InputError as exc:
            skipped.append({"frequency_ghz":frequency,"reason":str(exc)})
            continue
        gathered.append(FrequencyTerms(frequency,left,right,terminal,excluded,limit))
    if not gathered:
        raise InputError("No measurable standard transfer remains on the common frequency set.")
    audit = [record.public(accept) for record in gathered]
    reused = [record["frequency_ghz"] for record in audit if record["disposition_external_witness_passes_previous_calibration"]]
    corrected = [record["frequency_ghz"] for record in audit if record["disposition_external_witness_passes_current_calibration"]]
    return gathered,{"original_probe_id":original.info["probe"],"independent_probe_id":returning.info["probe"],
                     "common_frequencies_with_old_plane_witness":reused,"common_frequencies_with_refreshed_plane":corrected,
                     "missing_witness_frequencies":skipped,"physical_gamma_error_limit":accept,
                     "independent_termination_retests":audit}


def _slope(frequency, phase, minimum_points):
    if len(frequency)<minimum_points:
        return None
    f = np.asarray(frequency,dtype=float)
    values = np.unwrap(phase)
    matrix = np.column_stack((np.ones_like(f),f-f.mean()))
    beta = np.linalg.lstsq(matrix,values,rcond=None)[0]
    rms = float(np.sqrt(np.mean((matrix@beta-values)**2)))
    delay_ns = float(-beta[1]/(2*np.pi))
    return {"effective_round_trip_delay_ns":delay_ns,"tracked_phase_fit_rms_rad":rms,
            "mean_unwrapped_phase_rad":float(beta[0]),"relative_tracking_phase_rad":values.tolist()}


def cable_witness(original, returning, settings):
    terms,records = compare(original,returning,settings)
    speed = float_value(settings.get("coax_velocity_fraction",.67),"Declared signal propagation fraction",.05,1.0)
    phase = [record.phase_change() for record in terms]
    frequencies = [record.frequency for record in terms]
    curve = _slope(frequencies,phase,3)
    trace = []
    plane_limit = records["physical_gamma_error_limit"]
    for point in terms:
        rails = point.held()
        error = max((datum.cross_error for datum in rails),default=None)
        local = max((datum.new_error for datum in rails),default=None)
        trace.append({"frequency_ghz":point.frequency,"complex_tracking_phase_rad":point.phase_change(),
                      "amplitude_tracking_ratio":point.gain_change(),"reused_model_hold_error_gamma":error,
                      "new_model_hold_error_gamma":local,"tolerance_gamma":plane_limit})
    if curve is not None:
        curve["model_derived_effective_length_um"] = curve["effective_round_trip_delay_ns"]*speed*299792.458*.5
        residual_limit = float_value(settings.get("maximum_tracking_line_residual_rad",.035),
                                     "Allowed tracking phase-line residual",.0001,1.)
        curve["can_describe_as_constant_electrical_delay"] = curve["tracked_phase_fit_rms_rad"]<=residual_limit
        curve["physical_interpretation"] = "Effective reference-plane delay is model based. Independent termination errors determine calibration usability."
    return trace,records|{"terminated_phase_drift_profile":trace,"measured_reference_delay_check":curve}
