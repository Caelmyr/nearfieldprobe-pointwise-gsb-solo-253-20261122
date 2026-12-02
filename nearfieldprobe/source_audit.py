"""Observe the physical scanner trajectory, common read windows, and raw acquisition exports."""

import csv
from dataclasses import dataclass
from io import StringIO

import numpy as np

from .geometry import Box
from .native import InputError, complex_parts, digest, float_value, int_value, npy_bytes, zip_bytes, compact_json, points


@dataclass(frozen=True)
class NativeRead:
    frequency: int
    sweep: int
    support: np.ndarray
    magnitude: np.ndarray
    status: np.ndarray
    times: np.ndarray
    raw: np.ndarray

    @classmethod
    def read(cls, capture, frequency, sweep):
        scan,support = capture.receive(frequency,sweep)
        receiver = np.abs(scan)
        clip = receiver>=capture.info["noise_floor_adu"]
        in_range = support&~clip
        classes = np.where(~support,0,np.where(clip,2,1)).astype(np.int8)
        return cls(frequency,sweep,in_range,receiver,classes,capture.array("scan_times")[sweep],scan)

    def site(self, row, column):
        return {"receiver_magnitude":float(self.magnitude[row,column]) if self.status[row,column] else None,
                "complex_receiver_ratio":complex_parts(self.raw[row,column]) if self.support[row,column] else None,
                "native_qualified":bool(self.support[row,column]),
                "raw_position_class":["unobserved","working","outside_receiver_range"][self.status[row,column]],
                "measured_scan_row_time_s":float(self.times[row])}


def _sweep_summary(read, capture, area, altitude, settings):
    minimum = int_value(settings.get("minimum_receiver_cells_per_row",4),"Minimum supported I/Q cells in a recorded row",1,capture.grid.width)
    elapsed_all = np.diff(read.times)
    nominal = float(np.median(np.abs(elapsed_all)))
    margin = float_value(settings.get("maximum_clock_step_factor",1.8),"Allowed factor over median row interval",1.01,50.)
    actual_travel = np.argsort(read.times)
    delta = np.diff(read.times[actual_travel])
    fill_gaps = np.r_[False,delta>nominal*margin]
    lookup_missing = {int(row) for row,value in zip(actual_travel,fill_gaps) if value}
    rows = []
    for row in range(capture.grid.height):
        if not area[row].any():
            continue
        used = area[row]&read.support[row]
        supports = used&altitude[row]
        pos = capture.grid.point(0,row)[1]
        rows.append({"physical_y_um":pos,"region_row":row,
                     "row_time_s":float(read.times[row]),"actual_receiver_points":int(used.sum()),
                     "simultaneous_height_points":int(supports.sum()),"recorded_clock_gap":row in lookup_missing,
                     "enough_original_cells":used.sum()>=minimum})
    return rows, nominal, margin


def row_timing(capture,frequency,box,settings):
    area = box.mask(capture.shape)
    height = capture.array("height_support")
    selected = capture.sweep(settings.get("sweep"))
    raw = NativeRead.read(capture,frequency,selected)
    result, nominal, margin = _sweep_summary(raw,capture,area,height,settings)
    qualifies = [row for row in result if row["enough_original_cells"] and not row["recorded_clock_gap"]]
    row_image = np.broadcast_to(raw.times[:,None],capture.shape)
    qualified = np.array([r for r in range(capture.grid.height) if any(one["region_row"]==r for one in qualifies)])
    local = area&np.isin(np.arange(capture.grid.height)[:,None],qualified)
    row_coordinates = capture.grid.origin_y+np.arange(capture.grid.height)*capture.grid.dy
    chronological = row_coordinates[np.argsort(raw.times)]
    departure = np.r_[0.,np.diff(chronological)]
    by_row = np.empty(capture.grid.height)
    by_row[np.argsort(raw.times)] = departure
    represented = np.broadcast_to(by_row[:,None],capture.shape)
    facts = {"source_frequency_ghz":capture.frequencies[frequency],"original_sweep":capture.sweeps[selected],
             "row_travel":capture.info["scan_direction"][selected],"inventory_of_original_rows":result,
             "nominal_measured_row_step_s":nominal,"allowed_row_step_factor":margin,
             "original_common_clock_height_cells":int(np.sum(area&height&raw.support&local)),
             "receiver_clip_or_out_of_range_cells":int(np.sum(area&(raw.status==2))),
             "method":"Original elapsed times order the real scan rows. Local signal and height support remain separate."}
    return row_image,represented,local,raw.status,area,facts


def multi_scan_coverage(capture, frequency, options, box):
    selected = box.mask(capture.shape)
    truth = capture.array("height_support")
    preferred = np.array([capture.info["scan_direction"][i]=="forward" for i in range(capture.count)])
    counts = []
    for group in (preferred,~preferred):
        witnessed = []
        for sweep in np.flatnonzero(group):
            raw = NativeRead.read(capture,frequency,int(sweep))
            measured = raw.support & truth & selected
            witnessed.append(measured)
        counts.append(np.sum(witnessed,axis=0,dtype=np.int16) if witnessed else np.zeros(capture.shape,dtype=np.int16))
    a,b = counts
    cover = selected&(a>0)&(b>0)
    result = []
    for row in range(capture.grid.height):
        valid = selected[row]
        paired = cover[row]
        if valid.any():
            result.append({"row":row,"selected_cells":int(valid.sum()),"joint_travel_support":int(paired.sum()),
                           "minimum_forward_samples_if_seen":int(a[row,paired].min()) if paired.any() else None,
                           "minimum_reverse_samples_if_seen":int(b[row,paired].min()) if paired.any() else None})
    return (a,b),cover,{"directional_support_rows":result,"pixels_observed_in_both_actual_directions":int(cover.sum()),
                        "selected_original_frequency_ghz":capture.frequencies[frequency],
                        "basis":"A real sample is qualified only when the receiver and the independent height are both supported."}


def _csv():
    stream = StringIO()
    return stream,csv.writer(stream,lineterminator="\n")


def stage_csv(capture):
    output,writer = _csv()
    writer.writerow(["sweep","travel","row","physical_y_um","original_elapsed_s","nominal_stage_gap_um",
                     "supported_height_samples","median_original_stage_height_um"])
    height = capture.array("height_support")
    for sweep in range(capture.count):
        layers = capture.array("lift")[sweep]
        nominal = float(capture.array("sweep_height")[sweep])
        for row in range(capture.grid.height):
            moment = capture.clock(sweep,row)
            local = height[row]
            indicator = float(np.median(layers[row,local])) if np.any(local) else ""
            writer.writerow([moment["sweep_id"],moment["recorded_travel"],row,capture.grid.point(0,row)[1],
                             moment["elapsed_s"],nominal,int(local.sum()),indicator])
    return output.getvalue().encode("utf-8")


def terminal_csv(capture):
    output,writer = _csv()
    writer.writerow(["frequency_ghz","termination","role","raw_repeat","receiver_I","receiver_Q",
                     "certified_I","certified_Q","observed"])
    levels = capture.array("standard_raw")
    valid = capture.array("standard_support")
    standard = capture.array("standard_known")
    for frequency, hz in enumerate(capture.frequencies):
        for ref,label in enumerate(capture.standards.names):
            certified = complex_parts(standard[frequency,ref])
            role = "independent-witness" if ref in capture.standards.held else "reference-fit"
            for index,value in enumerate(levels[frequency,ref]):
                observed = bool(valid[frequency,ref,index])
                decoded = complex_parts(value) if observed else ["",""]
                writer.writerow([hz,label,role,index,*decoded,*certified,observed])
    return output.getvalue().encode("utf-8")


EXPORTS = {"stage":stage_csv,"termination":terminal_csv}


def point_stack(capture, columns, options):
    position = points(columns,capture.shape)
    column,row = position
    requested = options.get("frequency_ghz")
    freq = tuple(range(len(capture.frequencies))) if requested is None else (capture.frequency(requested),)
    rows = []
    for f in freq:
        for s in range(capture.count):
            scan = NativeRead.read(capture,f,s)
            actual = capture.clock(s,row)
            rows.append({"original_sweep":actual["sweep_id"],"frequency_ghz":capture.frequencies[f],
                         "original_direction":actual["recorded_travel"]}|scan.site(row,column))
    return {"original_point":list(position),"physical_xy_um":list(capture.grid.point(*position)),
            "source_sha256":capture.input_hash,"original_trace":rows}


def patch(capture, frequency, sweep, center, radius):
    column,row = points(center,capture.shape)
    width = int_value(radius,"Native source window radius",1,40)
    height = capture.array("height")
    bounds = Box(max(0,column-width),max(0,row-width),
                 min(capture.grid.width,column+width+1),min(capture.grid.height,row+width+1))
    sliced = bounds.slices()
    iq,present = capture.receive(frequency,sweep)
    known = capture.array("height_support")
    local = {
        "raw-iq.npy":npy_bytes(iq[sliced]),
        "receiver-support.npy":npy_bytes(present[sliced]),
        "height.npy":npy_bytes(height[sliced]),
        "height-support.npy":npy_bytes(known[sliced]),
        "actuator-lift.npy":npy_bytes(capture.array("lift")[sweep][sliced]),
    }
    clocks = capture.array("scan_times")[sweep,bounds.top:bounds.bottom]
    local["original-row-times.npy"] = npy_bytes(clocks)
    refs = {label:{"bytes":len(data),"sha256":digest(data)} for label,data in local.items()}
    details = {"format":"nearfieldprobe-patch/1","source_sha256":capture.input_hash,"original_grid":capture.grid.public(),
               "original_bbox_xyxy":bounds.as_list(),"original_sweep":capture.sweeps[sweep],
               "frequency_ghz":capture.frequencies[frequency],"members":refs}
    return zip_bytes(local|{"manifest.json":compact_json(details)})
