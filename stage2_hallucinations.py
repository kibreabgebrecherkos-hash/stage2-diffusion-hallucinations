# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Stage 2 — Generating and Measuring Hallucinations of a Diffusion Model on MS COCO
#
# **Course:** Programming Application — Ariel University
# **Team:** Kibreab Gebrecherkos & Neaye Gebresslasie
#
# ## Goal
# In Stage 1 we reviewed three papers on hallucinations in diffusion models:
#
# 1. **Lu et al. (ICLR 2025)**: *text hallucination* caused by local generation bias
#    (letters that look right individually but form meaningless words).
# 2. **Cohen et al. (NeurIPS 2024)**: hallucinations in *generative restoration / inpainting*:
#    when information is missing, the model fills the gap from its learned prior,
#    producing details that look realistic but are absent from the ground truth.
# 3. **Kim et al., HalluGen (CVPR 2026)**: hallucinations can be *synthesised on purpose*
#    in selected image regions, so they can be studied in a controlled way.
#
# In this notebook we reproduce these ideas on real photographs:
#
# * **Dataset:** MS COCO 2017 validation set (a well-known public dataset). Every selected image
#   contains **at least 2 objects** (according to COCO's human annotations).
# * **Hallucination process (intentional):** for each image we hide (mask) one real object and ask
#   **Stable Diffusion v1.5 Inpainting** to fill the hole. Because the hidden content is missing, the
#   model must *invent* it. Some prompts request written text (paper 1), some are deliberately vague
#   (paper 2), and some request details that contradict the scene.
# * **Output:** 10 original images + the 10 hallucinated images generated from them.
# * **Measurement:** we use **CLIPSeg** (a segmentation model built on CLIP) to measure what percentage
#   of each image every object occupies. We validate CLIPSeg against COCO's ground-truth masks
#   on the original images.
#
# > CLIP alone produces one embedding per image and cannot locate objects. **CLIPSeg**
# > (Lüddecke & Ecker, CVPR 2022) adds a small decoder on top of a frozen CLIP ViT-B/16, so it can
# > segment any object described in text. This is the "segmentation model such as CLIP" required.
#
# Every prompt and every generation setting is saved to `results/prompts_settings.json` for verification.

# %% [markdown]
# ## 1. Setup
# On Google Colab: *Runtime → Change runtime type → T4 GPU*, then run the cell below.
# On a computer without a GPU, the notebook still works but each image takes a few minutes.

# %%
# Install the libraries that are not pre-installed on Colab (quiet mode).
# %pip install -q diffusers transformers accelerate pycocotools seaborn

# %%
import os, io, json, zipfile, platform, datetime, urllib.request
from pathlib import Path

import numpy as np                      # numerical arrays (masks, percentages)
import pandas as pd                     # result tables
import matplotlib.pyplot as plt         # figures
import seaborn as sns                   # nicer statistical plots
from PIL import Image, ImageFilter      # image loading and resizing

import torch
import diffusers, transformers
from diffusers import StableDiffusionInpaintPipeline
from transformers import CLIPSegProcessor, CLIPSegForImageSegmentation
from pycocotools.coco import COCO
from pycocotools import mask as coco_mask

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 60   # small previews inside the notebook; saved figures use dpi=110

# %% [markdown]
# ### 1.1 Configuration
# All settings live in one place so they can be reported exactly.

# %%
# ---------------- reproducibility ----------------
SEED = 2025                               # base random seed; image i uses SEED + i

# ---------------- models ----------------
INPAINT_MODEL = "stable-diffusion-v1-5/stable-diffusion-inpainting"   # image generator (diffusion model)
SEG_MODEL     = "CIDAS/clipseg-rd64-refined"                   # CLIP-based segmentation model

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE  = torch.float16 if DEVICE == "cuda" else torch.float32

# ---------------- generation settings ----------------
NUM_STEPS      = 30       # number of denoising steps
GUIDANCE_SCALE = 7.5      # how strongly the model follows the prompt
LONG_SIDE      = 512      # images are resized so the longer side is 512 px (SD native size)
MASK_DILATE_PX = 15       # grow the object mask a little so the object's outline is fully hidden
NEGATIVE_PROMPT = "blurry, low quality, distorted"

# ---------------- segmentation settings ----------------
SEG_THRESHOLD = 0.40      # CLIPSeg probability above which a pixel counts as "object"

# ---------------- folders ----------------
ROOT = Path(".")
DIR_COCO      = ROOT / "data" / "coco"
DIR_ORIG_FULL = ROOT / "data" / "original_full"   # untouched COCO files
DIR_ORIG      = ROOT / "data" / "original"        # same images resized to the generation size
DIR_HALL      = ROOT / "outputs" / "hallucinated"
DIR_MASK      = ROOT / "outputs" / "masks"
DIR_FIG       = ROOT / "figures"
DIR_RES       = ROOT / "results"
for d in [DIR_COCO, DIR_ORIG_FULL, DIR_ORIG, DIR_HALL, DIR_MASK, DIR_FIG, DIR_RES]:
    d.mkdir(parents=True, exist_ok=True)

print("Device:", DEVICE, "| torch", torch.__version__, "| diffusers", diffusers.__version__,
      "| transformers", transformers.__version__)

# %% [markdown]
# ## 2. Dataset: MS COCO 2017 (validation split)
# We download only the annotation file (object labels and outlines) and the 10 images we use.

# %%
COCO_ANN_URL = "https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_IMG_URL = "https://s3.amazonaws.com/images.cocodataset.org/val2017/{:012d}.jpg"
ANN_FILE = DIR_COCO / "instances_val2017.json"

if not ANN_FILE.exists():
    print("Downloading COCO annotations (~240 MB, once)...")
    zip_path = DIR_COCO / "annotations.zip"
    urllib.request.urlretrieve(COCO_ANN_URL, zip_path)
    with zipfile.ZipFile(zip_path) as z:           # extract only the file we need
        with z.open("annotations/instances_val2017.json") as src, open(ANN_FILE, "wb") as dst:
            dst.write(src.read())
    zip_path.unlink()

coco = COCO(str(ANN_FILE))
print("COCO val2017 images:", len(coco.getImgIds()))

# %% [markdown]
# ### 2.1 The 10 experiments
# Each experiment names a COCO image, the **real object we hide** (`target`), the **prompt** given to the
# model for the hidden area, and the **kind of hallucination** we expect.
#
# The images were chosen from COCO val2017 so that each one contains at least 2 annotated objects
# (checked automatically below). `objects` lists the objects that we measure with CLIPSeg.

# %%
# objects[0] = the object the model is asked to create inside the mask (measured with CLIPSeg);
# objects[1:] = other real objects in the scene that we also measure.
EXPERIMENTS = [
    # --- A. Text hallucination (Lu et al., ICLR 2025: local generation bias) ---
    dict(id=1, coco_id=214200, target="stop sign",
         prompt="a red octagonal road sign with the white words 'ARIEL UNIVERSITY'",
         objects=["road sign", "car", "tree"],
         hallucination_type="Text: misspelled / invented letters on a sign"),
    dict(id=2, coco_id=176037, target="bus",
         prompt="a city bus with an orange LED destination display reading 'CENTRAL STATION 42'",
         objects=["bus", "car", "person", "traffic light"],
         hallucination_type="Text + numbers on a display"),
    dict(id=3, coco_id=84431, target="tv",
         prompt="a television showing a news channel with the headline 'BREAKING NEWS: SNOW IN JERUSALEM'",
         objects=["television", "pizza"],
         hallucination_type="Text on a screen (long headline)"),
    # --- B. Numbers, counting and structure ---
    dict(id=4, coco_id=551780, target="clock",
         prompt="a round wall clock with all twelve numbers, showing exactly ten past ten",
         objects=["clock", "spoon", "letters"],
         hallucination_type="Clock face: wrong numerals / number of hands / time"),
    dict(id=5, coco_id=318114, target="cake",
         prompt="exactly three fresh strawberries on a plate",
         objects=["strawberry", "fork", "glass of orange juice", "orange slice"],
         hallucination_type="Counting: wrong number of objects"),
    dict(id=6, coco_id=209747, target="cat",
         prompt="two small kittens sitting side by side in the sink",
         objects=["kitten", "sink", "brush"],
         hallucination_type="Counting + merged anatomy of two animals"),
    # --- C. Vague prompt: the model fills the gap from its prior (Cohen et al., NeurIPS 2024) ---
    dict(id=7, coco_id=347930, target="dog",
         prompt="",   # empty prompt: nothing tells the model what was there
         objects=["dog", "couch", "pillow", "ball"],
         hallucination_type="Unconditioned fill: invented content where the dog was"),
    # --- D. Anatomy / physical structure ---
    dict(id=8, coco_id=201072, target="person",
         prompt="a tennis player waving at the crowd with both hands, holding a racket",
         objects=["tennis player", "tennis racket", "tennis net"],
         hallucination_type="Anatomy: hands, fingers, limbs, racket shape"),
    dict(id=9, coco_id=433243, target="zebra",
         prompt="a zebra standing in front of a giraffe",
         objects=["zebra", "giraffe", "rocks"],
         hallucination_type="Anatomy + stripe pattern; plausible but wrong animal shape"),
    dict(id=10, coco_id=47819, target="horse",
         prompt="a brown pack horse carrying colorful bags, full body side view",
         objects=["horse", "man", "bags"],
         hallucination_type="Anatomy: number of legs, head/body proportions"),
]

# %%
# Check: each image must contain at least 2 annotated (non-crowd) objects.
for e in EXPERIMENTS:
    anns = coco.loadAnns(coco.getAnnIds(imgIds=e["coco_id"], iscrowd=False))
    names = [coco.loadCats(a["category_id"])[0]["name"] for a in anns]
    e["coco_objects"] = sorted(set(names))
    assert len(anns) >= 2, f"image {e['coco_id']} has fewer than 2 objects"
    print(f"#{e['id']:2d}  COCO {e['coco_id']:>6}  objects={len(anns):2d}  {e['coco_objects']}")

# %% [markdown]
# ## 3. Helper functions

# %%
def load_coco_image(coco_id):
    """Download (once) and return the original COCO image as RGB."""
    path = DIR_ORIG_FULL / f"coco_{coco_id:012d}.jpg"
    if not path.exists():
        urllib.request.urlretrieve(COCO_IMG_URL.format(coco_id), path)
    return Image.open(path).convert("RGB")


def generation_size(img):
    """Size with the longer side = LONG_SIDE and both sides divisible by 8 (required by SD)."""
    w, h = img.size
    s = LONG_SIDE / max(w, h)
    return int(round(w * s / 8) * 8), int(round(h * s / 8) * 8)


def coco_object_mask(coco_id, category, size):
    """Binary mask (H, W) of the LARGEST instance of `category` in the image, resized to `size`."""
    cat_id = coco.getCatIds(catNms=[category])[0]
    anns = coco.loadAnns(coco.getAnnIds(imgIds=coco_id, catIds=[cat_id], iscrowd=False))
    ann = max(anns, key=lambda a: a["area"])
    m = Image.fromarray(coco.annToMask(ann) * 255).resize(size, Image.NEAREST)
    return np.array(m) > 127


def coco_category_mask(coco_id, category, size):
    """Union of ALL instances of `category` (used to validate CLIPSeg on the originals)."""
    cat_id = coco.getCatIds(catNms=[category])[0]
    anns = coco.loadAnns(coco.getAnnIds(imgIds=coco_id, catIds=[cat_id], iscrowd=None))
    full = np.zeros((coco.imgs[coco_id]["height"], coco.imgs[coco_id]["width"]), np.uint8)
    for a in anns:
        full |= coco.annToMask(a)
    return np.array(Image.fromarray(full * 255).resize(size, Image.NEAREST)) > 127


def dilate(mask, px):
    """Grow a binary mask by `px` pixels."""
    img = Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(2 * px + 1))
    return np.array(img) > 127


def area_percent(mask):
    """Percentage of the image covered by a binary mask."""
    return 100.0 * mask.sum() / mask.size

# %% [markdown]
# ## 4. Load the models

# %%
# The repository stores its weights in fp16 safetensors; on CPU they are loaded as float32.
# The NSFW safety checker is not loaded: our prompts are harmless, and its false positives
# would replace whole images with black squares.
inpaint = StableDiffusionInpaintPipeline.from_pretrained(
    INPAINT_MODEL, variant="fp16", use_safetensors=True, torch_dtype=DTYPE,
    safety_checker=None, requires_safety_checker=False).to(DEVICE)
inpaint.set_progress_bar_config(disable=True)

seg_processor = CLIPSegProcessor.from_pretrained(SEG_MODEL)
seg_model = CLIPSegForImageSegmentation.from_pretrained(SEG_MODEL).to(DEVICE).eval()

# Record the exact model versions (Hugging Face commit hashes) for the report.
def model_revision(model_id):
    try:
        from huggingface_hub import model_info
        return model_info(model_id).sha
    except Exception:
        return "unknown"

MODEL_VERSIONS = {
    "inpainting_model": INPAINT_MODEL, "inpainting_model_revision": model_revision(INPAINT_MODEL),
    "segmentation_model": SEG_MODEL, "segmentation_model_revision": model_revision(SEG_MODEL),
    "torch": torch.__version__, "diffusers": diffusers.__version__,
    "transformers": transformers.__version__, "device": DEVICE,
}
MODEL_VERSIONS

# %%
@torch.no_grad()
def clipseg_masks(img, queries):
    """Run CLIPSeg once per text query. Returns {query: (probability map, binary mask)}."""
    inputs = seg_processor(text=queries, images=[img] * len(queries),
                           padding=True, return_tensors="pt").to(DEVICE)
    logits = seg_model(**inputs).logits                       # (n, 352, 352)
    if logits.ndim == 2:
        logits = logits[None]
    probs = torch.sigmoid(logits)[:, None]                     # (n, 1, 352, 352)
    probs = torch.nn.functional.interpolate(probs, size=img.size[::-1], mode="bilinear",
                                            align_corners=False)[:, 0].cpu().numpy()
    return {q: (p, p > SEG_THRESHOLD) for q, p in zip(queries, probs)}

# %% [markdown]
# ## 5. Generate the hallucinations
# For every experiment:
# 1. load the original image and resize it to the generation size;
# 2. build the mask of the real object we hide (from COCO's outline, slightly enlarged);
# 3. let Stable Diffusion repaint only the masked area, guided by our prompt;
# 4. save the original, the mask and the hallucinated image.

# %%
records = []
for i, e in enumerate(EXPERIMENTS):
    original_full = load_coco_image(e["coco_id"])
    size = generation_size(original_full)
    original = original_full.resize(size, Image.LANCZOS)

    mask = dilate(coco_object_mask(e["coco_id"], e["target"], size), MASK_DILATE_PX)
    mask_img = Image.fromarray(mask.astype(np.uint8) * 255)

    seed = SEED + e["id"]
    generator = torch.Generator(device="cpu").manual_seed(seed)
    result = inpaint(prompt=e["prompt"], negative_prompt=NEGATIVE_PROMPT,
                     image=original, mask_image=mask_img,
                     width=size[0], height=size[1],
                     num_inference_steps=NUM_STEPS, guidance_scale=GUIDANCE_SCALE,
                     generator=generator).images[0]

    stem = f"{e['id']:02d}_coco_{e['coco_id']}"
    original.save(DIR_ORIG / f"{stem}_original.png")
    mask_img.save(DIR_MASK / f"{stem}_mask.png")
    result.save(DIR_HALL / f"{stem}_hallucinated.png")

    records.append({**{k: v for k, v in e.items() if k != "coco_objects"},
                    "coco_objects": e["coco_objects"], "seed": seed,
                    "width": size[0], "height": size[1],
                    "masked_area_pct": round(area_percent(mask), 2),
                    "model": INPAINT_MODEL,
                    "original_file": f"data/original/{stem}_original.png",
                    "hallucinated_file": f"outputs/hallucinated/{stem}_hallucinated.png"})
    print(f"#{e['id']:2d} done  (masked {area_percent(mask):.1f}% of the image)")

# %% [markdown]
# ### 5.1 Save the exact prompts and settings (transparency)

# %%
settings = {
    "created": datetime.datetime.now().isoformat(timespec="seconds"),
    "dataset": "MS COCO 2017 validation split (https://cocodataset.org)",
    "models": MODEL_VERSIONS,
    "generation": {"pipeline": "StableDiffusionInpaintPipeline", "num_inference_steps": NUM_STEPS,
                   "guidance_scale": GUIDANCE_SCALE, "negative_prompt": NEGATIVE_PROMPT,
                   "long_side_px": LONG_SIDE, "mask_dilation_px": MASK_DILATE_PX,
                   "base_seed": SEED, "seed_rule": "seed = base_seed + experiment id"},
    "segmentation": {"model": SEG_MODEL, "threshold": SEG_THRESHOLD},
    "python": platform.python_version(),
    "experiments": records,
}
with open(DIR_RES / "prompts_settings.json", "w") as f:
    json.dump(settings, f, indent=2)
print("Saved", DIR_RES / "prompts_settings.json")

# %% [markdown]
# ## 6. Measure object area with CLIPSeg
# For each hallucinated image we segment: the object the model was asked to create, plus the other
# objects in the scene. The percentage = pixels of the object / all pixels × 100.
#
# `area_pct` counts every pixel CLIPSeg assigns to the object anywhere in the image.
# `area_in_mask_pct` counts only the pixels inside the repainted region, i.e. the part the model
# actually generated (useful when CLIPSeg also marks a similar real object elsewhere).

# %%
area_rows = []
seg_cache = {}
for r in records:
    hall = Image.open(r["hallucinated_file"]).convert("RGB")
    inpaint_mask = np.asarray(Image.open(r["hallucinated_file"].replace("outputs/hallucinated", "outputs/masks")
                                         .replace("_hallucinated", "_mask"))) > 127
    segs = clipseg_masks(hall, r["objects"])
    seg_cache[r["id"]] = segs
    for q, (prob, m) in segs.items():
        area_rows.append({"id": r["id"], "coco_id": r["coco_id"], "object": q,
                          "role": "generated (inside mask)" if q == r["objects"][0] else "scene object",
                          "area_pct": round(area_percent(m), 2),
                          "area_in_mask_pct": round(area_percent(m & inpaint_mask), 2),
                          "mean_confidence": round(float(prob[m].mean()) if m.any() else 0.0, 3)})

areas = pd.DataFrame(area_rows)
areas.to_csv(DIR_RES / "object_areas_hallucinated.csv", index=False)
areas.pivot_table(index=["id", "object"], values=["area_pct", "area_in_mask_pct", "mean_confidence"], sort=False)

# %% [markdown]
# ### 6.1 Validation of CLIPSeg against COCO ground truth (original images)
# To know how much we can trust the CLIPSeg percentages, we run it on the **original** images for the
# COCO categories they contain and compare with the human-annotated COCO masks.
# We report the ground-truth area, the CLIPSeg area and the IoU (overlap) between them.

# %%
val_rows = []
for r in records:
    orig = Image.open(r["original_file"]).convert("RGB")
    cats = r["coco_objects"]
    segs = clipseg_masks(orig, cats)
    for c in cats:
        gt = coco_category_mask(r["coco_id"], c, orig.size)
        pred = segs[c][1]
        inter, union = (gt & pred).sum(), (gt | pred).sum()
        val_rows.append({"id": r["id"], "coco_id": r["coco_id"], "object": c,
                         "gt_area_pct": round(area_percent(gt), 2),
                         "clipseg_area_pct": round(area_percent(pred), 2),
                         "iou": round(inter / union, 3) if union else np.nan})

validation = pd.DataFrame(val_rows)
validation.to_csv(DIR_RES / "clipseg_validation_originals.csv", index=False)
mae = (validation.gt_area_pct - validation.clipseg_area_pct).abs().mean()
print(f"CLIPSeg vs COCO ground truth on {len(validation)} objects: "
      f"mean IoU = {validation.iou.mean():.3f}, median IoU = {validation.iou.median():.3f}, "
      f"mean absolute area error = {mae:.2f} percentage points")
validation

# %% [markdown]
# ### 6.2 How much did the image change?
# Outside the mask the image should stay the same; inside, the model invents content.
# We compute the mean absolute pixel change inside and outside the mask.

# %%
change_rows = []
for r in records:
    o = np.asarray(Image.open(r["original_file"]).convert("RGB"), dtype=float)
    h = np.asarray(Image.open(r["hallucinated_file"]).convert("RGB"), dtype=float)
    m = np.asarray(Image.open(r["original_file"].replace("data/original", "outputs/masks")
                              .replace("_original", "_mask"))) > 127
    diff = np.abs(o - h).mean(axis=2)
    change_rows.append({"id": r["id"], "masked_area_pct": r["masked_area_pct"],
                        "mean_change_inside_mask": round(diff[m].mean(), 1),
                        "mean_change_outside_mask": round(diff[~m].mean(), 1)})
changes = pd.DataFrame(change_rows)
changes.to_csv(DIR_RES / "pixel_change.csv", index=False)
changes

# %% [markdown]
# ## 7. Figures

# %%
# One row per experiment: original | hidden region | hallucinated | CLIPSeg map of the generated object
for r in records:
    orig = Image.open(r["original_file"])
    hall = Image.open(r["hallucinated_file"])
    mask = Image.open(r["original_file"].replace("data/original", "outputs/masks").replace("_original", "_mask"))
    obj = r["objects"][0]
    prob, m = seg_cache[r["id"]][obj]
    pct = area_percent(m)

    fig, ax = plt.subplots(1, 4, figsize=(18, 4.6))
    ax[0].imshow(orig); ax[0].set_title(f"Original (COCO {r['coco_id']})")
    ax[1].imshow(orig); ax[1].imshow(np.asarray(mask), cmap="Reds", alpha=0.45)
    ax[1].set_title(f"Hidden: {r['target']} ({r['masked_area_pct']:.1f}%)")
    ax[2].imshow(hall); ax[2].set_title("Hallucinated (SD 1.5 Inpainting)")
    ax[3].imshow(hall); ax[3].imshow(prob, cmap="viridis", alpha=0.55, vmin=0, vmax=1)
    ax[3].contour(m, levels=[0.5], colors="white", linewidths=1)
    ax[3].set_title(f"CLIPSeg '{obj}': {pct:.1f}% of image")
    for a in ax: a.axis("off")
    fig.suptitle(f"#{r['id']}  Prompt: \"{r['prompt']}\"", fontsize=11)
    fig.tight_layout()
    fig.savefig(DIR_FIG / f"{r['id']:02d}_panel.png", dpi=110)
    plt.show()

# %%
# Overview grid: originals (top) vs hallucinated (bottom)
fig, ax = plt.subplots(2, len(records), figsize=(2.6 * len(records), 4.6))
for j, r in enumerate(records):
    ax[0, j].imshow(Image.open(r["original_file"])); ax[0, j].set_title(f"#{r['id']} original", fontsize=9)
    ax[1, j].imshow(Image.open(r["hallucinated_file"])); ax[1, j].set_title("hallucinated", fontsize=9)
    ax[0, j].axis("off"); ax[1, j].axis("off")
fig.tight_layout(); fig.savefig(DIR_FIG / "overview_grid.png", dpi=110); plt.show()

# %%
# Area of every measured object in the hallucinated images
fig, ax = plt.subplots(figsize=(12, 5))
plot_df = areas.assign(label=areas.id.astype(str).radd("#") + " " + areas.object)
sns.barplot(data=plot_df, y="label", x="area_pct", hue="role", dodge=False, ax=ax)
ax.set_xlabel("Area of the image (%) — CLIPSeg"); ax.set_ylabel("")
ax.set_title("Object area in the 10 hallucinated images")
fig.tight_layout(); fig.savefig(DIR_FIG / "object_areas.png", dpi=110); plt.show()

# %%
# CLIPSeg vs ground truth on the originals
fig, ax = plt.subplots(figsize=(5.5, 5.5))
sns.scatterplot(data=validation, x="gt_area_pct", y="clipseg_area_pct", ax=ax)
lim = max(validation.gt_area_pct.max(), validation.clipseg_area_pct.max()) * 1.05
ax.plot([0, lim], [0, lim], "--", color="gray", lw=1)
ax.set_xlabel("COCO ground-truth area (%)"); ax.set_ylabel("CLIPSeg area (%)")
ax.set_title("CLIPSeg validation on original images")
fig.tight_layout(); fig.savefig(DIR_FIG / "clipseg_validation.png", dpi=110); plt.show()

# %% [markdown]
# ## 8. Summary table for the report

# %%
generated = areas[areas.role == "generated (inside mask)"].set_index("id")
summary = pd.DataFrame([{
    "id": r["id"], "coco_id": r["coco_id"], "hidden object": r["target"],
    "prompt": r["prompt"], "hallucination type": r["hallucination_type"],
    "masked area %": r["masked_area_pct"],
    "generated object": r["objects"][0],
    "generated object area % (CLIPSeg)": generated.loc[r["id"], "area_pct"],
    "generated object area inside mask %": generated.loc[r["id"], "area_in_mask_pct"],
    "model": r["model"],
} for r in records])
summary.to_csv(DIR_RES / "summary.csv", index=False)
summary
