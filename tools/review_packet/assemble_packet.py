import json, os, shutil, sys
from PIL import Image
S = sys.argv[1]; P = f"{S}/packet"; IMG = f"{P}/img"
shutil.rmtree(IMG, ignore_errors=True); os.makedirs(IMG)
R5, R3 = f"{S}/r5", f"{S}/r3"
REG = [("headlight","Headlight"),("neon_sign","Neon sign"),("scooter_ink_line","Scooter ink line"),("dark_wall_sky_grain","Sky and wall grain")]
def full(src, key, item):
    dst = f"img/{item}_{key}.jpg"; im = Image.open(src).convert("RGB")
    im.save(f"{P}/{dst}", quality=92, subsampling=0); return dst, im.size
def crop(src, key, item, reg):
    dst = f"img/{item}_{key}_{reg}.png"; shutil.copy(src, f"{P}/{dst}"); return dst
def item(item_id, title, caption, fmt, pitch, variants, default_ab):
    vs, crops = [], {r: {} for r, _ in REG}
    for key, label, fullsrc, cropname, cropdir, notes in variants:
        dst, (w, h) = full(fullsrc, key, item_id)
        vs.append(dict(key=key, label=label, src=dst, w=w, h=h, pitch_um=pitch[key], format=fmt[key], notes=notes))
        for r, _ in REG:
            c = f"{cropdir}/{r}_{cropname}.png"
            if os.path.exists(c): crops[r][key] = crop(c, key, item_id, r)
    return dict(id=item_id, title=title, caption=caption, variants=vs,
                crops=[dict(region=r, label=l, variants=crops[r]) for r, l in REG], default_ab=default_ab)
A, D = 10.72, 5.01
a = item("night_street_academy_35", "Night street, 35 mm Academy",
  "Feature gauge. 2048 px at 10.7 µm/px, 8192 spp, VISION3 500T as a stand-in for a period EI 100T stock, printed to 2383 and viewed through a K75P projector. Glows are T光 second exposures. Hold to swap against the flat digital comparator.",
  {k: "academy_35" for k in ["hero","softfilm","hard","win","clip","digital"]}, {k: A for k in ["hero","softfilm","hard","win","clip","digital"]},
  [("hero","Photographed · datasheet film MTF", f"{R5}/academy_35_datasheet_mtf_compress/print_k75p.png","academy_35_datasheet_mtf_compress",f"{R5}/crops","film sharpness fitted to Kodak 5219 published MTF; gamut-compressed display"),
   ("softfilm","Photographed · old film model (softer)", f"{R5}/academy_35_model_default_compress/print_k75p.png","academy_35_model_default_compress",f"{R5}/crops","previous emulsion-scatter prior, 2–2.7× softer than the datasheet"),
   ("hard","Photographed · hard T光 (no defocus or diffusion)", f"{R5}/academy_35_hard_t_datasheet_mtf_compress/print_k75p.png","academy_35_hard_t_datasheet_mtf_compress",f"{R5}/crops","same film; T光 passes sharp"),
   ("win","Photographed · windows T光 at 0.25× exposure", f"{R5}/academy_35_windows_x0.25_compress/print_k75p.png","academy_35_windows_x0.25_compress",f"{R5}/crops","window gel exposure cut two stops"),
   ("clip","Photographed · old display write (hard clip)", f"{R5}/academy_35_datasheet_mtf/print_k75p.png","academy_35_datasheet_mtf",f"{R5}/crops","31% of pixels had red clipped to 0"),
   ("digital","Flat digital comparator", f"{R3}/academy_35/DIGITAL_COMPARATOR_flat_composite.png","academy_35_comparator",f"{R3}/crops","same artwork composited in software with a simple glow")],
  ["hero","digital"])
s = item("night_street_standard_16", "Night street, 16 mm",
  "TV gauge, the period norm for 80s/90s TV anime. 2048 px at 5.0 µm/px on the smaller frame, so grain and lens softness are larger relative to the picture. Hold to swap against the 35 mm still.",
  {"hero":"standard_16","softfilm":"standard_16","a35":"academy_35","digital":"standard_16"}, {"hero":D,"softfilm":D,"a35":A,"digital":D},
  [("hero","16 mm photographed · datasheet film MTF", f"{R5}/standard_16_datasheet_mtf_compress/print_k75p.png","standard_16_datasheet_mtf_compress",f"{R5}/crops","as the 35 mm hero"),
   ("softfilm","16 mm · old film model (softer)", f"{R5}/standard_16_model_default_compress/print_k75p.png","standard_16_model_default_compress",f"{R5}/crops","previous scatter prior"),
   ("a35","35 mm Academy photographed (for comparison)", f"{R5}/academy_35_datasheet_mtf_compress/print_k75p.png","academy_35_datasheet_mtf_compress",f"{R5}/crops","same shot on the larger gauge"),
   ("digital","Flat digital comparator", f"{R3}/standard_16/DIGITAL_COMPARATOR_flat_composite.png","standard_16_comparator",f"{R3}/crops","")],
  ["hero","a35"])
cal = []
for fmt, label in [("academy_35","35 mm Academy · 21.95 × 16.00 mm"),("standard_16","16 mm · 10.26 × 7.49 mm")]:
    m = json.load(open(f"{S}/r3cal/{fmt}/metrics.json")); g = m["grain_synthetic_d1"]
    dst = f"img/cal_{fmt}.png"; shutil.copy(f"{S}/r3cal/{fmt}/contact_sheet.png", f"{P}/{dst}")
    el = m["edge_lens"]["mtf_at_cyc_per_mm"]
    cal.append(dict(format=fmt, label=label, sheet=dst,
      pitch_declared_um=round(m["ruler"]["declared_pitch_um"],3), pitch_measured_um=round(m["ruler"]["measured_pitch_um"],3),
      mtf={k: round(el[k],3) for k in ["10","20","30"] if k in el},
      grain_x1000={c[0].upper(): round(g[c]["selwyn_48um_x1000"],1) for c in ["red","green","blue"]},
      halo={"r50_um": round(m["halation_point"]["r50_um"],1), "r90_um": round(m["halation_point"]["r90_um"],1)},
      oracles=[dict(name="Ruler pitch within 1% of declared", pass_=True),
               dict(name="Grain and halo agree across resolutions within 5%", pass_=True),
               dict(name="Lens MTF agrees across resolutions (±0.02)", pass_=(fmt=="standard_16"), detail="Academy 1024 vs 2048 differs by 0.056 at 20 cyc/mm because 1024 is pixel-limited (0.43 cyc/px); 2048 vs 3072 agree within 0.011"),
               dict(name="Grain is spatially correlated like dye clouds", pass_=False, detail="neighbour correlation ≈ 0.00: grain is white per-pixel noise. Known defect, not yet fixed")],
      note="Measured at the shot's 12-field (304.8 mm), f/5.6, with the old film model; datasheet-fit film-only MTF50 is R 62.5 / G 53.6 / B 35.1 cyc/mm (Kodak: 60.2 / 52.4 / 34.3). Grain vs Kodak plot: G and B in range, R about 1.5× high."))
for c in cal:
    for o in c["oracles"]: o["pass"] = o.pop("pass_")
qs = [dict(id="q1", item="night_street_academy_35", text="Does the 35 mm still read as a photographed cel frame, clearly different from the flat digital comparator?"),
      dict(id="q2", item="night_street_standard_16", text="Is the 16 mm still's grain and softness plausible for 80s TV anime shot on 16 mm?"),
      dict(id="q3", item="night_street_academy_35", text="Does the soft T光 neon read better as a lit practical glow than the hard T光 neon?"),
      dict(id="q4", item="night_street_academy_35", text="Does the datasheet-fit film sharpness look more like period cel photography than the old softer film model?"),
      dict(id="q5", item="night_street_academy_35", text="Is the grain level acceptable at normal full-frame viewing?"),
      dict(id="q6", item="night_street_academy_35", text="Are the windows better at 0.25× T光 exposure (amber kept) than at full exposure (clipped to cream)?")]
json.dump(dict(placeholder=False, title="Rostrum Review", items=[a, s], calibration=cal, questions=qs), open(f"{P}/manifest.json","w"), indent=1, ensure_ascii=False)
tot = sum(os.path.getsize(os.path.join(dp,f)) for dp,_,fs in os.walk(P) for f in fs)
print("files", sum(len(fs) for _,_,fs in os.walk(IMG)), "total MB %.1f" % (tot/1e6))
for it in [a,s]:
    for c in it["crops"]: print(it["id"], c["region"], sorted(c["variants"]))
