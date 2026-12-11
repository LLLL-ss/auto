import sys, copy
sys.path.insert(0, sys.argv[1])
from ruralav.config import load_config, validate_vehicle
from ruralav.vehicle.controller import VehicleController, DriveTarget
from ruralav.vehicle import protocol
cfg = load_config(None)
v = cfg['vehicle']
# A: manual commands while estop latched
c = VehicleController(v)
c.emergency_stop(0.)
cmd = c.poll(0.); print('A1', cmd.text); c.sent(0.)
try:
    c.send_manual(protocol.raw('D249')); c.send_manual(protocol.raw('C200'))
    out=[]; t=0.
    for i in range(40):
        t += .05; x = c.poll(t)
        if x: out.append(x.text); c.sent(t)
    print('A2 latched=', c.estop_latched, 'sent while latched:', out)
except Exception as e:
    print('A2 refused', e)
# B: reset while estop not delivered, then engage
c = VehicleController(v)
c.emergency_stop(0.); c.poll(0.); c.failed(0.)   # B1 not delivered
c.reset_emergency(); c.engage(.1)
print('B pending', c.estop_pending, 'engaged', c.engaged)
t=.1; seq=[]
for i in range(120):
    t += .05
    c.set_target(DriveTarget('cruise', 0.), t)
    x = c.poll(t)
    if x: seq.append((round(t,2), x.text)); c.sent(t)
print('B seq', seq[:12])
# C: dangerous configs accepted?
for name, patch in (('STOP->cruise', lambda d: d['advisory_map'].__setitem__('STOP','cruise')),
                    ('no STOP key', lambda d: d['advisory_map'].pop('STOP')),
                    ('released=150', lambda d: d['throttle'].update(released=150, floor=150, cruise=150, slow=150)),
                    ('brake.hold=1', lambda d: d['brake'].update(hold=1)),
                    ('resume_delay 0', lambda d: d['timing'].update(resume_delay_s=0.))):
    cc = copy.deepcopy(cfg); patch(cc['vehicle'])
    try:
        validate_vehicle(cc); print('C accepted', name)
    except Exception as e:
        print('C rejected', name, e)
# D: quantize symmetry and band
c = VehicleController(v)
for seqv in ([0,.46,.3,.24],[0,-.46,-.3,-.24],[0,1.6,1.4,1.2,.9],[0,-1.6,-1.4,-1.2,-.9],[0,2.5,1.5],[0,-2.5,-1.5]):
    c._steer_desired=None; c._steer_trend=0; r=[]
    for u in seqv:
        c.set_target(DriveTarget('cruise',u),0.); r.append(c._steer_desired)
    print('D', seqv, r)
# E: released throttle used in hold with released=150
cc = copy.deepcopy(cfg); cc['vehicle']['throttle'].update(released=150, floor=150, cruise=150, slow=150)
c = VehicleController(cc['vehicle']); c.engage(0.); t=0.; s=[]
for i in range(10):
    t+=.2; c.set_target(DriveTarget('hold',0.),t); x=c.poll(t)
    if x: s.append(x.text); c.sent(t)
print('E hold sequence with released=150:', s)
