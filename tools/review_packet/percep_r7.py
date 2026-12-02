import json, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, torch
from PIL import Image
import flip_evaluator as fe, pycvvdp
from pycvvdp.display_model import vvdp_display_photometry, vvdp_display_geometry
P = sys.argv[1]
geom = vvdp_display_geometry((2560, 1440), distance_m=0.6, diagonal_size_inches=27)
PPD = float(geom.get_ppd())
cv = pycvvdp.cvvdp(display_photometry=vvdp_display_photometry.load('standard_fhd', []), display_geometry=geom, quiet=True, device=torch.device('cpu'))
def prep(a, b, scale):
    h = min(a.height, b.height); w = min(a.width, b.width)
    a = a.crop((0, 0, w, h)); b = b.crop((0, 0, w, h))
    if scale != 1:
        s = (round(w * scale), round(h * scale)); a = a.resize(s, Image.LANCZOS); b = b.resize(s, Image.LANCZOS)
    return a, b
def metrics(a, b):
    A = np.asarray(a, dtype=np.float32) / 255; B = np.asarray(b, dtype=np.float32) / 255
    ta = torch.from_numpy(A).permute(2, 0, 1)[None, :, None]; tb = torch.from_numpy(B).permute(2, 0, 1)[None, :, None]
    jod, _ = cv.predict(tb, ta, dim_order='BCFHW', frames_per_second=0)
    em, mean, _ = fe.evaluate(A, B, 'LDR', inputsRGB=True, applyMagma=False, parameters={'ppd': PPD})
    return dict(jod=round(float(jod), 2), flip_mean=round(float(mean), 4))
m = json.load(open(f'{P}/manifest.json')); items = {i['id']: i for i in m['items']}
out = {}
for q in m['questions']:
    if q['id'] not in ('q9', 'q10', 'q11', 'q12'): continue
    c = q['compare']; it = items[c['item']]; v = {x['key']: x for x in it['variants']}
    a = Image.open(f"{P}/{v[c['a']]['src']}").convert('RGB'); b = Image.open(f"{P}/{v[c['b']]['src']}").convert('RGB')
    r = dict(full=metrics(*prep(a, b, 0.6)))
    if c.get('region'):
        cr = [x for x in it['crops'] if x['region'] == c['region']][0]
        r['crop'] = metrics(Image.open(f"{P}/{cr['variants'][c['a']]}").convert('RGB'), Image.open(f"{P}/{cr['variants'][c['b']]}").convert('RGB'))
    out[q['id']] = r; print(q['id'], r, flush=True)
json.dump(out, open(f'{P}/../percep_r7.json', 'w'), indent=1)
