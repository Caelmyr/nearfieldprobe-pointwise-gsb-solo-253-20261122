"""Supported scan quality operations on native relief and recovered electrical images."""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from . import materials
from .native import InputError, float_value, object_value
from .source_tools import cover, optical_quality, quality, registration, scale, texture, transects
from .source_tools.values import InputError as SourceError


@dataclass(frozen=True)
class Gate:
    title: str
    callback: object
    physical: str
    pair: bool = False


GATES = MappingProxyType({
    "uniform-panel":Gate("Map uniform reference load tiles",quality.flatness_grid,"electrical"),
    "lateral-target":Gate("Measure slanted electrical reference edge spread",optical_quality.inspect_edge,"electrical"),
    "probe-focal-cells":Gate("Locate probe-gradient response by observed tiles",quality.focus_grid,"electrical"),
    "directional-response":Gate("Compare measured across-row and along-row contrast",quality.symmetry_check,"electrical"),
    "clearance":Gate("Measure clearance from unsupported original cells",cover.survey_gap,"geometry"),
    "rough-relief":Gate("Measure local relief spread before applying coupling",texture.surface_roughness,"geometry"),
    "directional-relief":Gate("Measure machining relief direction on supported sites",texture.surface_direction,"geometry"),
    "periodic-relief":Gate("Measure detrended periodic relief",texture.ripple_spectrum,"geometry"),
    "electrical-edge-density":Gate("Localize concentrated electrical gradients",texture.edge_density,"electrical"),
    "witness-ruler":Gate("Cross-check scanner pitch with a known physical line",scale.scale_crosscheck,"geometry"),
    "witness-area":Gate("Cross-check scanner pitch from a witnessed patch",scale.polygon_scale,"geometry"),
    "path-length":Gate("Measure a physical path through supported scan",scale.distance_read,"geometry"),
    "supported-strip":Gate("Measure an electrical strip on the native raster",transects.transect,"electrical"),
    "strip-return":Gate("Compare a physical electrical strip in an independent return",transects.boundary_difference,"electrical",True),
    "mark-alignment":Gate("Estimate physical return placement using independent fiducials",registration.registration_report,"geometry",True),
    "paired-height":Gate("Compare physical height after aligning independent marks",registration.paired_light,"geometry",True),
    "height-overlay":Gate("Review measured height registration coverage",registration.overlay_payload,"geometry",True),
})


@dataclass(frozen=True)
class Scales:
    um_per_pixel: float

    @property
    def mm_per_pixel(self):
        return self.um_per_pixel/1000.


@dataclass(frozen=True)
class Plane:
    plane: np.ndarray
    valid: np.ndarray
    metadata: Scales

    @property
    def shape(self):
        return self.plane.shape


def gates():
    return [{"id":name,"title":row.title,"calibrated_domain":row.physical,"pair":row.pair} for name,row in GATES.items()]


def _frame(capture, frequency, options, kind, bounds):
    if not np.isclose(capture.grid.dx,capture.grid.dy,rtol=1e-5,atol=0):
        raise InputError("These geometry diagnostics require equal physical X/Y sampling. Raw and material operations retain anisotropic pitch.")
    if kind=="geometry":
        mode = options.get("diagnostic_source","relief")
        if mode=="landmark":
            image = capture.array("landmark")
            available = capture.array("landmark_support")
            if image is None:
                raise InputError("This scanner export does not include a fiducial image.")
        elif mode=="relief":
            image = capture.array("height")
            available = capture.array("height_support")
        elif mode=="gap":
            image = capture.gap(capture.sweep(options.get("sweep")))
            available = capture.array("height_support")
        else:
            raise InputError("Choose recorded relief, physical gap or raw landmark view.")
    else:
        base = materials.recover(capture,options,frequency=frequency)
        available = base.support&base.consistency&base.physical_passive
        if options.get("diagnostic_source","capacitance")=="conductance":
            image = base.conductance_us
        else:
            image = base.capacitance_ff
    if bounds is None:
        shown = image[available]
        if len(shown)<4:
            raise InputError("The source does not support a measurable detector field.")
        offset = float(np.percentile(shown,1))
        width = max(float(np.percentile(shown,99)-offset),.001)
        origin = float_value(options.get("normalization_origin",offset),"Scalar normalization origin",-1e6,1e6)
        denominator = float_value(options.get("normalization_range",width),"Scalar normalization width",.000001,1e6)
        bounds = origin,denominator
    normal = (image-bounds[0])/bounds[1]
    kept = available & np.isfinite(normal)
    return Plane(normal,kept,Scales(capture.grid.dx)),bounds


def _coordinates(roi, name):
    if name in ("path-length","supported-strip","strip-return"):
        mark = (roi.bottom+roi.top-1)/2
        return [[roi.left,mark],[roi.right-1,mark]]
    return [[roi.left,roi.top],[roi.right-1,roi.top],[roi.right-1,roi.bottom-1],[roi.left,roi.bottom-1]]


def analyse(capture, returning, frequency, options, roi, paired):
    selected = options.get("check", "mark-alignment" if paired else "uniform-panel")
    operation = GATES.get(selected)
    if operation is None or paired!=operation.pair:
        raise InputError("Choose a scanner diagnostic with the required source count.")
    baseline, bounds = _frame(capture,frequency,options,operation.physical,None)
    direct = object_value(options.get("diagnostic_settings",{}),"Original image diagnostic parameters").copy()
    direct.setdefault("points",_coordinates(roi,selected))
    report_sources = [capture.public()]
    args = [baseline]
    if paired:
        if capture.input_hash==returning.input_hash or capture.specimen!=returning.specimen:
            raise InputError("Choose a separate original scanner return of the same physical coupon.")
        returned,_ = _frame(returning,frequency,options,operation.physical,bounds)
        args.append(returned)
        report_sources.append(returning.public())
    try:
        details, maps = operation.callback(*args,direct)
    except SourceError as exc:
        raise InputError(str(exc)) from exc
    facts = {"scanner_check":operation.title,"source_observed_quantity":operation.physical,
             "normalization_for_display_and_thresholds":{"origin":bounds[0],"span":bounds[1]},
             "original_datum_and_sources":report_sources,
             "native_diagnostics":details}
    return facts,maps
