"""Source-bound readouts and stable export text."""

import csv
from io import StringIO

from .geometry import Box, PixelLine
from .native import InputError, complex_parts, points


def _fields(value, prefix=""):
    if isinstance(value,dict):
        for key, member in sorted(value.items()):
            combined = prefix+"."+str(key) if prefix else str(key)
            yield from _fields(member,combined)
    elif isinstance(value,list):
        for index, member in enumerate(value):
            yield from _fields(member,f"{prefix}[{index}]")
    else:
        yield prefix, value


def domain_csv(result):
    output = StringIO()
    writer = csv.writer(output,lineterminator="\n")
    writer.writerow(("operation",result.operation))
    writer.writerow(("source_sha256",";".join(result.input_hashes)))
    writer.writerow(("field","value"))
    for key,value in _fields(result.summary):
        writer.writerow((key,value if value is not None else ""))
    writer.writerow(("layer","title","unit","support","minimum","maximum","median"))
    for layer in result.layers:
        record = layer.payload()
        values = record["statistics"]
        writer.writerow((layer.identity,layer.title,layer.unit,record["pixels_supported"],values["minimum"],
                         values["maximum"],values["median"]))
    return output.getvalue().encode("utf-8")


def replay_check(saved, entering):
    same = saved.pack()==entering.pack()
    expected = saved.base_manifest()==entering.base_manifest()
    layer_names_equal = [a.identity for a in saved.layers]==[a.identity for a in entering.layers]
    return {"ok":same,"manifest_matches":expected,"layer_sequence_matches":layer_names_equal}


def raw_point(capture, frequency, sweep, position):
    column,row = points(position,capture.shape)
    grid = capture.grid.point(column,row)
    signal,support = capture.receive(frequency,sweep)
    known = bool(support[row,column])
    has_height = bool(capture.array("height_support")[row,column])
    return {"column":column,"row":row,"position_um":list(grid),"row_clock":capture.clock(sweep,row),
            "frequency_ghz":capture.frequencies[frequency],"original_receiver_support":known,
            "receiver_iq":complex_parts(signal[row,column]) if known else None,
            "height_support":has_height,
            "surface_height_um":float(capture.array("height")[row,column]) if has_height else None,
            "stage_lift_um":float(capture.array("lift")[sweep,row,column]) if has_height else None,
            "actual_gap_um":float(capture.gap(sweep)[row,column]) if has_height else None,
            "source_sha256":capture.input_hash}


def image_profile(capture, layer, start, end):
    if layer.values.shape!=capture.shape:
        raise InputError("Only a result on the calibrated physical source grid has scanner coordinates.")
    line = PixelLine.from_options(start,end,capture.shape)
    native_border = Box(0,0,capture.grid.width,capture.grid.height)
    results = []
    for (column,row),distance in zip(line.cells(),line.distances(capture.grid),strict=True):
        measurement = layer.point(column,row)
        item = {"column":column,"row":row,"distance_um":distance,
                "physical_xy_um":list(capture.grid.point(column,row)),
                "on_capture_border":native_border.touches(column,row)}
        results.append(item|measurement)
    complete = int(sum(record["value"] is not None for record in results))
    return {"original_sha256":capture.input_hash,"profile_unit":layer.unit,"result_layer":layer.identity,
            "original_line":[list(line.start),list(line.end)],"native_profile_length_um":line.physical_length(capture.grid),
            "native_cells_in_line":len(results),"source_grid_cells":native_border.pixel_count,
            "directly_measured_profile_cells":complete,"original_values":results}


def profile_csv(data):
    stream = StringIO()
    writer = csv.writer(stream,lineterminator="\n")
    writer.writerow(["column","row","distance_um","physical_x_um","physical_y_um","value",data["profile_unit"],
                     "support_flags","physical_border"])
    for row in data["original_values"]:
        x,y = row["physical_xy_um"]
        writer.writerow([row["column"],row["row"],row["distance_um"],x,y,row["value"],row["unit"],row["flags"],
                         row["on_capture_border"]])
    return stream.getvalue().encode("utf-8")
