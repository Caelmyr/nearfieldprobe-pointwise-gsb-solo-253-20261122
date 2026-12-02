"""Repeatable numerical scanner exports for labelled inert fixtures."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .native import InputError, build_capture

F = np.array([2.5,3.5,5.,6.5,8.])
K = ("offset-short","matched","offset-open","load-brass","load-polymer","verification")
KNOWN = np.array([[-.93,.02],[.015,-.002],[.91,.02],[-.34,.31],[.42,.36],[-.61,-.18]])
HEIGHT,WIDTH = 46,64
ROW,COL = np.indices((HEIGHT,WIDTH),dtype=float)
PITCH = [.25,.25]
APPROACH = np.array([.075,.18,.35,.58,.82,1.15,1.48,1.92,2.45])
SWEEPS = np.array([.12,.26,.47,.78,1.16,1.65])
BASE = {"residual_uS":.42,"stray_fF":.72,"decay":.65,"coupling":.83}


@dataclass(frozen=True)
class Scene:
    identity: str
    title: str
    seed: int
    specimen: str
    probe: str = "tip-alpha"
    pattern: str = "checkered"
    drift: float = 0
    shift: tuple[int,int] = (0,0)
    descending: bool = True
    external_panel: bool = False


CASES = {one.identity:one for one in (
    Scene("relief-board","Relief board · independent port standards",137,"dielectric-board"),
    Scene("probe-return","Relief board · new probe and return scan",248,"dielectric-board","tip-beta",drift=.24),
    Scene("same-outline","Equal outline witness · uniform electrical sheet",486,"lift-coupon",pattern="uniform"),
    Scene("same-outline-loss","Equal outline witness · buried resistive strip",499,"lift-coupon",pattern="strip"),
    Scene("dispersion-plate","Frequency witness · conductivity and relaxation",537,"dispersion-coupon",pattern="dispersion"),
    Scene("depth-zero","Shallow film · independent depth standard",689,"laminate-coupon",pattern="shallow"),
    Scene("depth-one","Deep film · independent depth standard",759,"laminate-coupon",pattern="deep"),
    Scene("edge-scan","Metal step · witness gate",397,"edge-coupon",pattern="boundary"),
    Scene("edge-return","Metal step · shifted physical scanner window",417,"edge-coupon","tip-beta","boundary",.09,(3,-2)),
    Scene("defect-return","Relief board · known high-loss insert",862,"dielectric-board","tip-beta","defect",.21),
)}


def samples():
    return [{"id":one.identity,"title":one.title} for one in CASES.values()]


def wave_form(f):
    return (f/5.)**.22*np.exp(-1j*.20*(f-5.))


def material_capacitance(f, capacitance_ff, loss_us):
    return (np.asarray(loss_us)+1j*2*np.pi*f*np.asarray(capacitance_ff))*1e-6


def _one_port_coefficients(f, drift):
    d = (.027+.012j)*np.exp(1j*.17*(f-5)) + drift*(.035-.022j)
    s = (-.14+.09j)*np.exp(-1j*.14*(f-5)) + drift*(.035+.05j)
    t = (.83-.07j)*wave_form(f)*np.exp(1j*drift*.4)
    return d,s,t


def _raw(gamma, f, shift):
    d,s,t = _one_port_coefficients(f,shift)
    return d+t*gamma/(1-s*gamma)


def _known_standards(frequencies):
    slot = KNOWN[:,0]+1j*KNOWN[:,1]
    return np.stack([slot*np.exp(-1j*.034*(f-5.)) for f in frequencies])


def _receive_noise(rng, shape, sigma):
    return sigma*(rng.normal(size=shape)+1j*rng.normal(size=shape))


def _calibration(rng, drift, raw_noise):
    known = _known_standards(F)
    values = np.repeat(np.stack([_raw(gamma,f,drift) for f,gamma in zip(F,known)])[:,:,None],7,2)
    values += _receive_noise(rng,values.shape,raw_noise)
    support = np.ones(values.shape,dtype=bool)
    support[1,3,1:3] = False
    support[4,1,0] = False
    support[0,5,0] = False
    return known,values,support


def _layout(scene):
    x = COL+scene.shift[0]
    y = ROW+scene.shift[1]
    step = 0.41*((x>27)&(x<55))+0.14*((y>21)&(y<34))
    hill = .24*np.exp(-(((x-43)/11)**2+((y-16)/8)**2))
    texture = .022*np.sin(x/4.) + .018*np.cos(y/5.)
    return x,y,step+hill+texture


def _material(scene, f):
    x,y,top = _layout(scene)
    amount = np.full(top.shape,7.)
    capacity = np.full(top.shape,5.)
    shape1 = ((x-20)/7.)**2+((y-19)/10.)**2<1.
    shape2 = (x>=38)&(x<=50)&(y>=23)&(y<=34)
    strip = ((x>25)&(x<36)&(y>9)&(y<37))
    if scene.pattern in ("checkered","defect"):
        amount += 3*shape1+11*shape2
        capacity += 4.6*shape1+1.2*shape2
    if scene.pattern=="defect":
        extra = ((x-43)/4.)**2+((y-27)/4.)**2<1
        amount += 14*extra
    if scene.pattern=="strip":
        amount += 12*strip
    if scene.pattern=="dispersion":
        # A passive Debye term provides frequency-dependent C and G at the same patch.
        omega_tau = 2*np.pi*f*.026
        relaxation = 8.0/(1+1j*omega_tau)
        extra = 1j*2*np.pi*f*relaxation*shape1
        return material_capacitance(f,capacity+shape2*2,amount+shape2*8)+extra*1e-6
    if scene.pattern=="boundary":
        amount += 22*(x>=31)
        capacity += 7.6*(x>=31)
    primary = material_capacitance(f,capacity,amount)
    return primary


def _probe(scene, f):
    amplitude = BASE["coupling"]*(1 + .028*(f-5.))
    depth = BASE["decay"]*(1 - .038*(f-5.))
    if scene.probe=="tip-beta":
        amplitude *= .88
        depth *= 1.22
    stray = material_capacitance(f,BASE["stray_fF"],BASE["residual_uS"])
    return amplitude,depth,stray


def _couple(gap, values, f, scene, buried=0.):
    amplitude,decay,stray = _probe(scene,f)
    k = amplitude/(1+((gap+buried)/decay)**2)
    return stray+k*values


def _reflection(admittance):
    return (1 - 50.*admittance)/(1 + 50.*admittance)


def _approach(rng, scene):
    values = np.stack([material_capacitance(f,[1.7,5.5,11.2],[2.3,9.,24.]) for f in F])
    raw = []
    for f, v in zip(F,values):
        combined = _couple(APPROACH[None,:],v[:,None],f,scene)
        raw.append(_raw(_reflection(combined),f,scene.drift))
    array = np.stack(raw)
    array += _receive_noise(rng,array.shape,1.6e-5)
    available = np.ones(array.shape,dtype=bool)
    available[2,1,5] = False
    return values,array,available


def _scan_fields(rng, scene, truth):
    surface = truth + rng.normal(0,.0028,truth.shape)
    x,y,_ = _layout(scene)
    height_support = np.ones(truth.shape,dtype=bool)
    height_support[31:35,6:11] = False
    if scene.identity.endswith("return"):
        height_support[12:14,28:34] = False
    delta = (.055*np.sin(x/8))[None,:,:] + (.012*np.cos(y/11))[None,:,:]
    shift = np.linspace(.002,.014,len(SWEEPS))[:,None,None]
    lift = truth+SWEEPS[:,None,None]+delta+shift
    lift += rng.normal(0,.0018,lift.shape)
    valid = np.ones((len(F),len(SWEEPS),*truth.shape),dtype=bool)
    valid[:,:,9:12,29:34] = False
    valid[:,3:,30:34,49:54] = False
    valid[3,1:3,:4,-9:] = False
    if scene.identity.endswith("return"):
        valid[:,:,-7:,-8:] = False
        valid[:,2,12:17,14:19] = False
    panel = (x>=8)&(x<=12)&(y>=8)&(y<=18)
    fiducial = np.where(((x-10)**2+(y-9)**2)<9,.79,.12)
    return lift,surface,height_support,valid,panel,fiducial


@lru_cache(maxsize=3)
def observation(identity):
    if identity not in CASES:
        raise InputError("Choose an available procedural teaching observation.")
    scene = CASES[identity]
    rng = np.random.default_rng(scene.seed)
    _,_,truth = _layout(scene)
    lift,surface,cover,valid,panel,fiducial = _scan_fields(rng,scene,truth)
    raw = []
    for frequency in F:
        source = _material(scene,frequency)
        gap = lift-truth
        base = _couple(gap,source[None,:,:],frequency,scene)
        if scene.pattern in ("shallow","deep"):
            depth = .20 if scene.pattern=="shallow" else .78
            x,y,_ = _layout(scene)
            patch = ((x-20)/7.)**2+((y-19)/10.)**2<1.
            film = material_capacitance(frequency,7.5,13.)*patch
            strength,decay,_ = _probe(scene,frequency)
            screened = strength*np.exp(-depth/.6)/(1.+((gap+depth)/decay)**2)
            base += screened*film[None,:,:]
        raw.append(_raw(_reflection(base),frequency,scene.drift))
    raw = np.stack(raw)
    raw += _receive_noise(rng,raw.shape,2.6e-5)
    standards,measured,kept = _calibration(rng,scene.drift,4.2e-5)
    known,approach,approach_support = _approach(rng,scene)
    directions = ["forward" if index%2==0 or not scene.descending else "reverse" for index in range(len(SWEEPS))]
    timing = np.stack([index*11.+.14*(np.arange(HEIGHT) if name=="forward" else np.arange(HEIGHT)[::-1])
                       for index,name in enumerate(directions)])
    header = {"title":scene.title,"specimen":scene.specimen,"provenance":"procedural-inert",
              "probe":scene.probe,"note":"Procedure-generated raw I/Q and independently sampled height, references, masks and row clocks. Inert teaching coupon and simplified near-field load.",
              "grid":{"pitch_um":PITCH,"origin_um":[scene.shift[0]*PITCH[0],scene.shift[1]*PITCH[1]],"datum":"table-a"},
              "sweeps":[f"z-{index}" for index in range(len(SWEEPS))],"scan_direction":directions,
              "frequencies_ghz":F.tolist(),"impedance_ohm":50.,"noise_floor_adu":1.7,
              "terminations":{"labels":list(K),"withheld":["verification"],"receiver_sigma":.000042,
                              "certificate":f"Procedural termination lab · {scene.probe}" }}
    fields = {"raw":raw,"support":valid,"lift":lift,"height":surface,"height_support":cover,
              "scan_times":timing,"sweep_height":SWEEPS,"standard_known":standards,"standard_raw":measured,
              "standard_support":kept,"trace_coupon":panel,"coupling_known":known,"coupling_raw":approach,
              "coupling_support":approach_support,"coupling_gap_um":APPROACH,
              "landmark":fiducial,"landmark_support":cover.copy()}
    return build_capture(header,fields)
