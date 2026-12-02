"""Immutable native radar-free, one-port microwave probe scan observations."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
import math
import re
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo

import numpy as np
from numpy.lib import format as npformat

VERSION = "nearfieldprobe-scan/1"
MAX_ZIP = 32 * 1024**2
MAX_EXPANDED = 64 * 1024**2
MAX_CELLS = 24_000_000
KEY = re.compile(r"^[a-z][a-z0-9_-]{0,39}$")


class InputError(ValueError):
    """The caller can correct the input and try again."""


def object_value(value, label):
    if not isinstance(value, dict):
        raise InputError(f"{label} must be an object.")
    return value


def string_value(value, label, length=100):
    if not isinstance(value, str) or not value.strip():
        raise InputError(f"{label} is required.")
    cleaned = value.strip()
    if len(cleaned) > length or any(ord(ch) < 32 for ch in cleaned):
        raise InputError(f"{label} contains unsupported characters or is too long.")
    return cleaned


def key_value(value, label):
    text = string_value(value, label, 40)
    if not KEY.fullmatch(text):
        raise InputError(f"{label} must use lowercase letters, numbers, hyphens or underscores.")
    return text


def float_value(value, label, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise InputError(f"{label} needs a numeric value.")
    if not minimum <= value <= maximum or not math.isfinite(value):
        raise InputError(f"{label} must be between {minimum} and {maximum}.")
    return float(value)


def int_value(value, label, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, int):
        raise InputError(f"{label} needs a whole number.")
    if not minimum <= value <= maximum:
        raise InputError(f"{label} must be between {minimum} and {maximum}.")
    return value


def points(value, shape, label="Point"):
    if not isinstance(value, list) or len(value) != 2:
        raise InputError(f"{label} needs column and row coordinates.")
    height, width = shape
    return (int_value(value[0], f"{label} column", 0, width - 1),
            int_value(value[1], f"{label} row", 0, height - 1))


def digest(data):
    return sha256(data).hexdigest()


def _json_scalar(element):
    if isinstance(element,np.generic):
        return element.item()
    raise TypeError(f"Unsupported JSON summary value {type(element).__name__}.")


def compact_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False,default=_json_scalar).encode("utf-8")


def _reject_constant(name):
    raise InputError(f"A metadata number may not use {name}.")


def _unique_keys(items):
    record = {}
    for name, value in items:
        if name in record:
            raise InputError(f"Metadata repeats the key {name}.")
        record[name] = value
    return record


def read_json(data):
    try:
        return json.loads(data, parse_constant=_reject_constant, object_pairs_hook=_unique_keys)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise InputError("Metadata must contain valid UTF-8 JSON.") from exc


def zip_bytes(files):
    output = BytesIO()
    with ZipFile(output, mode="w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path, payload in sorted(files.items()):
            member = ZipInfo(path, date_time=(2020, 1, 1, 0, 0, 0))
            member.compress_type = ZIP_DEFLATED
            member.external_attr = 0o100644 << 16
            archive.writestr(member, payload, compresslevel=6)
    return output.getvalue()


def npy_bytes(array):
    target=BytesIO()
    np.save(target,np.ascontiguousarray(array),allow_pickle=False)
    return target.getvalue()


def read_numerical(payload,label,cell_cap=MAX_CELLS):
    stream=BytesIO(payload)
    try:
        if npformat.read_magic(stream)!=(1,0):
            raise InputError(f"{label} needs NPY version 1.")
        shape,fortran,data_type=npformat.read_array_header_1_0(stream,max_header_size=4096)
    except InputError:
        raise
    except (ValueError,EOFError) as exc:
        raise InputError(f"{label} is not a valid numerical array.") from exc
    if not 1<=len(shape)<=4 or any(size<1 for size in shape):
        raise InputError(f"{label} uses an invalid numerical shape.")
    size=math.prod(shape)
    if data_type.kind not in "biufc" or data_type.itemsize not in (1,2,4,8,16) or fortran or size>cell_cap:
        raise InputError(f"{label} exceeds the supported numerical representation.")
    if size*data_type.itemsize!=len(payload)-stream.tell():
        raise InputError(f"The byte count of {label} differs from its declared extent.")
    return np.frombuffer(payload,dtype=data_type,offset=stream.tell()).reshape(shape)



REQUIRED = frozenset({
    "raw", "support", "lift", "height", "height_support", "scan_times", "sweep_height",
    "standard_known", "standard_raw", "standard_support", "trace_coupon",
    "coupling_known", "coupling_raw", "coupling_support", "coupling_gap_um",
})
OPTIONAL = frozenset({"landmark", "landmark_support"})
MAX_GRID = 224
MAX_SWEEPS = 12
MAX_FREQ = 16
MAX_REPEATS = 18
PROVENANCE = frozenset({"procedural-inert", "scanner-export"})
CHANNELS = ("real", "imaginary", "magnitude", "phase", "height", "lift")


def sequence(value, label, minimum, maximum):
    if not isinstance(value, list) or not minimum <= len(value) <= maximum:
        raise InputError(f"{label} requires {minimum}–{maximum} entries.")
    return value


def labels(values, label, count):
    names = tuple(key_value(v,label) for v in sequence(values,label,count,count))
    if len(set(names)) != len(names):
        raise InputError(f"{label} values must be distinct.")
    return names


def complex_parts(value):
    return [float(value.real),float(value.imag)]


def _array(fields, name, dtype, shape, from_value=None, to_value=None):
    values = fields.get(name)
    if values is None or values.dtype.kind not in dtype or values.shape != shape:
        raise InputError(f"Array {name} must have shape {shape} and the documented representation.")
    if values.dtype.kind != "b" and not np.isfinite(values).all():
        raise InputError(f"Array {name} must contain finite original values.")
    if from_value is not None and np.any(values < from_value):
        raise InputError(f"Array {name} contains values below the supported physical range.")
    if to_value is not None and np.any(values > to_value):
        raise InputError(f"Array {name} contains values above the supported physical range.")
    values.flags.writeable = False
    return values


@dataclass(frozen=True)
class Board:
    width: int
    height: int
    dx: float
    dy: float
    origin_x: float
    origin_y: float
    datum: str

    @classmethod
    def load(cls, content, height, width):
        grid = object_value(content,"Physical scanner grid")
        scales = sequence(grid.get("pitch_um"),"Physical scanner pitch",2,2)
        origin = sequence(grid.get("origin_um"),"Physical scanner datum coordinates",2,2)
        result = [float_value(item,"Physical pitch in µm",.0001,1e5) for item in scales]
        position = [float_value(item,"Physical origin in µm",-1e7,1e7) for item in origin]
        return cls(width,height,*result,*position,key_value(grid.get("datum"),"Scanner datum"))

    def point(self, column, row):
        return self.origin_x+self.dx*column,self.origin_y+self.dy*row

    def public(self):
        return {"width":self.width,"height":self.height,"pitch_um":[self.dx,self.dy],
                "origin_um":[self.origin_x,self.origin_y],"datum":self.datum,
                "axis_convention":"X increases with columns, Y increases with rows. Coordinates are pixel centers."}


@dataclass(frozen=True)
class StandardTable:
    names: tuple[str,...]
    held: tuple[int,...]
    sigma: float
    certificate: str

    @classmethod
    def read(cls, metadata, rows):
        raw = object_value(metadata,"One-port standard description")
        names = labels(raw.get("labels"),"Termination ID",rows)
        witness = tuple(key_value(value,"Withheld termination ID")
                        for value in sequence(raw.get("withheld"),"Withheld standards",1,rows-3))
        if len(set(witness))!=len(witness) or any(value not in names for value in witness):
            raise InputError("Withheld standards must name different observed terminations.")
        sigma = float_value(raw.get("receiver_sigma"),"Original I/Q component uncertainty",1e-8,.25)
        certificate = string_value(raw.get("certificate"),"Termination certificate label")
        return cls(names,tuple(names.index(v) for v in witness),sigma,certificate)

    def public(self):
        return {"labels":list(self.names),"withheld":[self.names[i] for i in self.held],
                "receiver_sigma":self.sigma,"certificate":self.certificate}


@dataclass(frozen=True)
class Capture:
    info: dict
    fields: dict
    input_hash: str
    grid: Board
    standards: StandardTable
    frequencies: tuple[float,...]
    sweeps: tuple[str,...]
    title: str
    specimen: str

    @property
    def shape(self):
        return self.grid.height,self.grid.width

    @property
    def pitch(self):
        return self.grid.dx

    @property
    def count(self):
        return len(self.sweeps)

    def array(self, name):
        return self.fields.get(name)

    def frequency(self, value=None):
        if value is None or value=="":
            return 0
        f = float_value(value,"Recorded frequency in GHz",.0001,500)
        nearest = int(np.argmin(np.abs(np.array(self.frequencies)-f)))
        if abs(self.frequencies[nearest]-f)>1e-7:
            raise InputError("Choose one of the original recorded frequencies.")
        return nearest

    def sweep(self, value=None):
        if value is None:
            return 0
        if isinstance(value,str) and value in self.sweeps:
            return self.sweeps.index(value)
        return int_value(value,"Original sweep index",0,len(self.sweeps)-1)

    def gap(self, sweep):
        return self.fields["lift"][sweep]-self.fields["height"]

    def receive(self, frequency, sweep):
        return self.fields["raw"][frequency,sweep],self.fields["support"][frequency,sweep]

    def frame(self, index, family="magnitude", frequency=0):
        if family not in CHANNELS:
            raise InputError("Choose a raw acquisition component.")
        if family == "height":
            return self.fields["height"],self.fields["height_support"]
        if family == "lift":
            return self.fields["lift"][index],self.fields["height_support"]
        wave, mask = self.receive(frequency,index)
        if family == "real":
            return wave.real,mask
        if family == "imaginary":
            return wave.imag,mask
        if family == "phase":
            return np.angle(wave),mask
        return np.abs(wave),mask

    def clock(self, sweep, row):
        return {"sweep_id":self.sweeps[sweep],"elapsed_s":float(self.fields["scan_times"][sweep,row]),
                "recorded_travel":self.info["scan_direction"][sweep]}

    def public(self):
        return {"title":self.title,"specimen":self.specimen,"provenance":self.info["provenance"],
                "source_note":self.info["note"],"source_sha256":self.input_hash,"physical_grid":self.grid.public(),
                "frequencies_ghz":list(self.frequencies),"sweeps":list(self.sweeps),
                "sweep_direction":self.info["scan_direction"],"probe":self.info["probe"],
                "impedance_ohm":self.info["impedance_ohm"],"reference":self.standards.public()}


def _frequencies(header, count):
    series = sequence(header.get("frequencies_ghz"),"Native frequency list",count,count)
    known = tuple(float_value(v,"Microwave frequency in GHz",.0001,500) for v in series)
    if np.any(np.diff(known)<=0):
        raise InputError("Native frequencies must strictly increase without duplicates.")
    return known


def _scan_tables(header, fields, count, h):
    ids = labels(header.get("sweeps"),"Sweep label",count)
    direction = sequence(header.get("scan_direction"),"Sweep travel",count,count)
    if any(value not in ("forward","reverse") for value in direction):
        raise InputError("Each sweep travel must be forward or reverse.")
    times = _array(fields,"scan_times","f",(count,h),0,1e7)
    ordered = np.diff(times,axis=1)
    for sweep, sweep_direction in enumerate(direction):
        delta = ordered[sweep] if sweep_direction=="forward" else -ordered[sweep]
        if np.any(delta<=0):
            raise InputError("Recorded row times disagree with the declared travel.")
    _array(fields,"sweep_height","f",(count,),-1e4,1e4)
    return ids


def _port_references(header, fields, frequency_count):
    native_standards = fields["standard_raw"]
    if native_standards.ndim != 3:
        raise InputError("Each termination needs frequency, standard and repeat axes.")
    n, repeats = native_standards.shape[1:]
    if not 4<=n<=12 or not 2<=repeats<=MAX_REPEATS:
        raise InputError("Use 4–12 terminations with 2–18 same-condition raw repeated reads.")
    shape = (frequency_count,n,repeats)
    _array(fields,"standard_raw","c",shape)
    _array(fields,"standard_support","b",shape)
    known = _array(fields,"standard_known","c",(frequency_count,n))
    if np.max(np.abs(known))>1.01:
        raise InputError("Certified reflection exceeds the passive reference bound.")
    return StandardTable.read(header.get("terminations"),n)


def _coupling_standards(fields, frequency_count):
    known = fields["coupling_known"]
    if known.ndim!=2 or known.shape[0]!=frequency_count or not 2<=known.shape[1]<=8:
        raise InputError("The approach standard needs 2–8 known local admittance values per frequency.")
    count = known.shape[1]
    levels = fields["coupling_gap_um"]
    if levels.ndim!=1 or not 4<=levels.size<=MAX_SWEEPS:
        raise InputError("The approach reference needs four or more physical gaps.")
    _array(fields,"coupling_known","c",(frequency_count,count))
    _array(fields,"coupling_gap_um","f",(levels.size,),0,10000)
    if np.any(np.diff(levels)<=0):
        raise InputError("Approach reference gaps must increase.")
    _array(fields,"coupling_raw","c",(frequency_count,count,levels.size))
    _array(fields,"coupling_support","b",(frequency_count,count,levels.size))


def validate_capture(header, fields, payload):
    if header.get("format")!=VERSION or set(fields)-REQUIRED-OPTIONAL or not REQUIRED<=set(fields):
        raise InputError("The scan contains an unsupported acquisition format or misses an original array.")
    if ("landmark" in fields)!=("landmark_support" in fields):
        raise InputError("Landmarks require a separately recorded support raster.")
    title = string_value(header.get("title"),"Observation title")
    specimen = key_value(header.get("specimen"),"Specimen ID")
    string_value(header.get("note"),"Acquisition context",480)
    key_value(header.get("probe"),"Probe identity")
    float_value(header.get("impedance_ohm"),"Reference impedance in ohms",1,10000)
    float_value(header.get("noise_floor_adu"),"Raw receiver clip magnitude",.1,10)
    if header.get("provenance") not in PROVENANCE:
        raise InputError("Declare the source as a procedural observation or scanner export.")
    raw = fields["raw"]
    if raw.ndim!=4:
        raise InputError("Native I/Q must have frequency, sweep, physical row and column axes.")
    f,s,h,w = raw.shape
    if not 1<=f<=MAX_FREQ or not 1<=s<=MAX_SWEEPS or any(not 8<=v<=MAX_GRID for v in (h,w)):
        raise InputError("Acquisition axes exceed the workbench dimensions.")
    frequencies = _frequencies(header,f)
    grid = Board.load(header.get("grid"),h,w)
    sweeps = _scan_tables(header,fields,s,h)
    expected = (f,s,h,w)
    _array(fields,"raw","c",expected)
    _array(fields,"support","b",expected)
    _array(fields,"lift","f",(s,h,w),-1e4,1e4)
    _array(fields,"height","f",(h,w),-1e4,1e4)
    _array(fields,"height_support","b",(h,w))
    _array(fields,"trace_coupon","b",(h,w))
    if "landmark" in fields:
        _array(fields,"landmark","f",(h,w))
        _array(fields,"landmark_support","b",(h,w))
    known = _port_references(header,fields,f)
    _coupling_standards(fields,f)
    return Capture(header,fields,digest(payload),grid,known,frequencies,sweeps,title,specimen)


def parse_capture(payload):
    if not isinstance(payload,bytes) or not payload or len(payload)>MAX_ZIP:
        raise InputError("Choose a native scanner ZIP of at most 32 MiB.")
    try:
        with ZipFile(BytesIO(payload),mode="r") as archive:
            members = archive.infolist()
            names = archive.namelist()
            legal = {"scan.json"}|{f"native/{key}.npy" for key in REQUIRED|OPTIONAL}
            if (set(names)-legal or "scan.json" not in names or len(set(names))!=len(members)
                    or any(m.is_dir() or m.flag_bits & 1 for m in members)):
                raise InputError("The scanner ZIP contains unknown, repeated or encrypted source members.")
            if sum(member.file_size for member in members)>MAX_EXPANDED or archive.getinfo("scan.json").file_size>28_000:
                raise InputError("The expanded scanner package exceeds the observation budget.")
            header = object_value(read_json(archive.read("scan.json")),"Native manifest")
            fields = {name[7:-4]:read_numerical(archive.read(name),name) for name in names if name!="scan.json"}
    except (BadZipFile,OSError,RuntimeError,NotImplementedError) as exc:
        raise InputError("The native scanner ZIP cannot be read.") from exc
    return validate_capture(header,fields,payload)


def build_capture(header, fields):
    metadata = {"format":VERSION}|header
    return zip_bytes({"scan.json":compact_json(metadata),
                      **{f"native/{name}.npy":npy_bytes(value) for name,value in fields.items()}})
