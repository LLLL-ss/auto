import sys, yaml, glob, os, json
root = sys.argv[1]
d = yaml.safe_load(open(os.path.join(root,'configs','default.yaml'),encoding='utf-8'))
def walk(o, base, p=''):
    for k, v in o.items():
        q = f'{p}.{k}' if p else str(k)
        if not isinstance(base, dict) or k not in base:
            print('  UNKNOWN', q); continue
        if isinstance(v, dict) and isinstance(base[k], dict):
            walk(v, base[k], q)
for f in sorted(glob.glob(os.path.join(root,'configs','*.yaml')))+sorted(glob.glob(os.path.join(root,'configs','*.json'))):
    if f.endswith('default.yaml'): continue
    data = yaml.safe_load(open(f,encoding='utf-8')) or {}
    print('==', os.path.basename(f))
    if f.endswith('vehicle_adjustment.json'): data = {'vehicle': data}
    if isinstance(data, dict): walk(data, d)
print('advisory_map', d.get('vehicle',{}).get('advisory_map'))
print('profiles', [ (p.get('name'), sorted(p.keys())) for p in d.get('camera_profiles') or []])
