import json, shutil, sys
from PIL import Image
S=sys.argv[1]; P=f"{S}/packet"; R=f"{S}/r6"
m=json.load(open(f"{P}/manifest.json"))
REG=["headlight","neon_sign","scooter_ink_line","dark_wall_sky_grain"]
add={"night_street_academy_35":[("crn","R6 · datasheet film, grain held fixed","academy_35_crn_white","common-random-number grain: same grain pattern across variants"),
                                 ("crnold","R6 · old film model, same grain","academy_35_modeldefault_crn_white","Q4 redone without the grain confound"),
                                 ("dye","R6 · dye-cloud grain + 2383 print MTF","academy_35_dyecloud_2383","grain clumps of 8/8/11 µm (prior), 48 µm granularity kept")],
     "night_street_standard_16":[("crn","R6 · 16 mm, grain held fixed","standard_16_crn_white","white per-pixel grain, CRN"),
                                  ("dye","R6 · 16 mm, dye-cloud grain + 2383 print MTF","standard_16_dyecloud_2383","grain clumps of 8/8/11 µm (prior)")]}
for it in m["items"]:
    for key,label,d,notes in add.get(it["id"],[]):
        v0=it["variants"][0]; dst=f"img/{it['id']}_{key}.jpg"
        im=Image.open(f"{R}/{d}/print_k75p.png").convert("RGB"); im.save(f"{P}/{dst}",quality=92,subsampling=0)
        it["variants"].append(dict(key=key,label=label,src=dst,w=im.size[0],h=im.size[1],pitch_um=v0["pitch_um"],format=v0["format"],notes=notes))
        for c in it["crops"]:
            cd=f"img/{it['id']}_{key}_{c['region']}.png"; shutil.copy(f"{R}/crops/{c['region']}_{d}.png",f"{P}/{cd}"); c["variants"][key]=cd
m["questions"]+= [dict(id="q7",item="night_street_standard_16",text="Compare 'grain held fixed' with 'dye-cloud grain + 2383 print MTF' (best on 16 mm at 1:1). Does the dye-cloud version look more like film grain?"),
                  dict(id="q8",item="night_street_academy_35",text="Q4 redone without the grain confound: 'R6 · datasheet film' vs 'R6 · old film model, same grain'. Can you see a sharpness difference at all?")]
json.dump(m,open(f"{P}/manifest.json","w"),indent=1,ensure_ascii=False)
print("ok")
