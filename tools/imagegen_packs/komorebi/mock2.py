"""T8: two unique shadow layers (komorebi2), face kept clear, half-speed sway (one cycle per 96 frames), no flicker."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
A = np.asarray(Image.open("audition/A_print.png").convert("RGB")).astype(float) / 255
H, W = A.shape[:2]; lin = np.where(A <= 0.04045, A / 12.92, ((A + 0.055) / 1.055) ** 2.4)
cw = round(1024 * 4096 / 2986); X0 = (1536 - cw) // 2
def lay(p):
    m = np.asarray(Image.open(p).convert("RGBA"))[..., 3] > 127
    return np.asarray(Image.fromarray(m.astype(np.uint8) * 255).crop((X0, 0, X0 + cw, 1024)).resize((W, H), Image.Resampling.NEAREST)) > 127
face = lay_face = np.asarray(Image.open("face_clear.png").crop((X0, 0, X0 + cw, 1024)).resize((W, H))) > 127
l1 = lay("../komorebi2/pack/shadow_layer1.png") & ~face; l2 = lay("../komorebi2/pack/shadow_layer2.png") & ~face
def sh(m, dx, dy):
    return ndimage.shift(m.astype(float), (dy, dx), order=1, mode="constant")
NF = 96; frames = []
for f in range(NF):
    d = (f // 2) * 2; t = 2 * np.pi * d / NF
    a = ndimage.gaussian_filter(sh(l1, 3.0 * np.sin(t), 1.2 * np.sin(t + 0.7)), 1.0)
    b = ndimage.gaussian_filter(sh(l2, -2.2 * np.sin(t + 2.1), 1.5 * np.sin(2 * t + 0.3)), 2.0)
    fac = (1 - 0.45 * a) * (1 - 0.45 * b)
    img = lin * fac[..., None]
    img = np.clip(np.where(img <= 0.0031308, img * 12.92, 1.055 * np.clip(img, 0, None) ** (1 / 2.4) - 0.055), 0, 1)
    frames.append(Image.fromarray((img * 255).astype(np.uint8)).crop((180, 40, 700, 560)).resize((440, 440), Image.Resampling.LANCZOS))
frames[0].save("audition/out/T8.webp", save_all=True, append_images=frames[1:], duration=42, loop=0, quality=60, method=4)
frames[0].save("/tmp/claude-1000/-home-s-org/86dddc60-3df0-4335-b061-54d5ed631351/scratchpad/t8_f0.jpg", quality=88)
print("ok")
