import bpy
import os

sc = bpy.context.scene
sc.render.engine = "CYCLES"

device = os.environ.get("BL_DEVICE", "OPTIX").upper()
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = device
prefs.get_devices()
for d in prefs.devices:
    d.use = (d.type == device)
sc.cycles.device = "GPU"

samples = os.environ.get("BL_SAMPLES", "")
if samples:
    sc.cycles.samples = int(samples)

if os.environ.get("BL_DENOISE", "1") == "1":
    sc.cycles.use_denoising = True
    try:
        sc.cycles.denoiser = "OPTIX" if device == "OPTIX" else "OPENIMAGEDENOISE"
    except Exception:
        pass

sc.view_settings.view_transform = "AgX"
sc.display_settings.display_device = "sRGB"
look = os.environ.get("BL_LOOK", "")
if look:
    sc.view_settings.look = look
exposure = os.environ.get("BL_EXPOSURE", "")
if exposure:
    sc.view_settings.exposure = float(exposure)

res = os.environ.get("BL_RES", "")
if res:
    w, h = res.lower().split("x")
    sc.render.resolution_x = int(w)
    sc.render.resolution_y = int(h)
    sc.render.resolution_percentage = 100

fmt = os.environ.get("BL_FORMAT", "PNG").upper()
if fmt == "PNG":
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.image_settings.color_depth = os.environ.get("BL_PNG_DEPTH", "8")
    sc.render.image_settings.compression = 15
elif fmt == "JPEG":
    sc.render.image_settings.file_format = "JPEG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.image_settings.quality = 95
elif fmt == "OPEN_EXR":
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.image_settings.color_depth = "16"
else:
    sc.render.image_settings.file_format = fmt

frames = os.environ.get("BL_FRAMES", "")
if frames:
    if "-" in frames:
        a, b = frames.split("-", 1)
        sc.frame_start = int(a)
        sc.frame_end = int(b)
    else:
        sc.frame_start = sc.frame_end = int(frames)
step = os.environ.get("BL_STEP", "")
if step:
    sc.frame_step = int(step)

sc.render.use_overwrite = os.environ.get("BL_OVERWRITE", "0") == "1"
sc.render.use_file_extension = True

out = os.environ.get("BL_OUTPUT", "")
if out:
    sc.render.filepath = out

if os.environ.get("BL_FILM_TRANSPARENT", "0") == "1":
    sc.render.film_transparent = True

print(
    "[blender-render] engine=%s device=%s gpu=%s samples=%s denoise=%s view=%s look=%s format=%s frames=%s-%s out=%s"
    % (
        sc.render.engine,
        sc.cycles.device,
        [(d.name, d.type, d.use) for d in prefs.devices if d.use],
        sc.cycles.samples,
        sc.cycles.use_denoising,
        sc.view_settings.view_transform,
        sc.view_settings.look,
        sc.render.image_settings.file_format,
        sc.frame_start,
        sc.frame_end,
        sc.render.filepath,
    )
)
