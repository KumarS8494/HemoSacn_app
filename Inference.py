import numpy as np
import cv2
import torch
from PIL import Image
from torchvision import transforms

from Model_def import MultiModalHbNet

# ---- OPTIONAL: paste your training Age/Weight/Height stats here to avoid any file ----
# Example: {"age": (34.1, 12.6), "body_weight_kg": (54.8, 11.2), "height_cm": (158.7, 8.9)}
NUMERIC_NORM_OVERRIDE = {}

# ----------------------------------------------------------------------
IMG_SIZE = 512
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

RESIZE_SHORT_SIDE = 512
CROP_TOP, CROP_BOTTOM, CROP_LEFT, CROP_RIGHT = 0.30, 0.26, 0.30, 0.26
CLAHE_CLIP = 2.0
CLAHE_GRID = (8, 8)
FINAL_SIZE = (512, 512)

NUMERIC_COLS = ["age", "body_weight_kg", "height_cm"]
CATEGORICAL_PREFIXES = ["gender", "complexion", "lighting", "religion", "race"]
GENDER_LABELS = {"M": "Male", "F": "Female (non-pregnant)", "P_W": "Pregnant woman"}

_eval_tfms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def crop_eyelid_bgr(img_bgr):
    h, w = img_bgr.shape[:2]
    scale = RESIZE_SHORT_SIDE / min(h, w)
    img = cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    y1, y2 = int(h * CROP_TOP), int(h * (1 - CROP_BOTTOM))
    x1, x2 = int(w * CROP_LEFT), int(w * (1 - CROP_RIGHT))
    img = img[y1:y2, x1:x2]
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_GRID)
    l = clahe.apply(l)
    img = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    return cv2.resize(img, FINAL_SIZE, interpolation=cv2.INTER_AREA)


# def crop_pil(pil_image):
#     bgr = cv2.cvtColor(np.array(pil_image.convert("RGB")), cv2.COLOR_RGB2BGR)
#     cropped = crop_eyelid_bgr(bgr)
#     return Image.fromarray(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB))
def crop_pil(pil_image):
    # Images are ALREADY cropped (model trained on Pic_1_cropped_lower_eye_lid_2).
    # Do NOT crop or CLAHE again — just return RGB; the eval transform resizes to 512.
    return pil_image.convert("RGB")


# ---- cohort-specific anaemia cut-offs (from the reference table) ----
# (normal_min, mild_min, moderate_min); severe is below moderate_min
_CUTOFFS = {"M": (13.0, 11.0, 8.0), "F": (12.0, 11.0, 8.0), "P_W": (11.0, 10.0, 7.0)}

CUTOFF_TABLE = {
    "Normal":           {"M": ">= 13",     "F": ">= 12",     "P_W": ">= 11"},
    "Mild anaemia":     {"M": "11 - 12.9", "F": "11 - 11.9", "P_W": "10.0 - 10.9"},
    "Moderate anaemia": {"M": "8 - 10.9",  "F": "8 - 10.9",  "P_W": "7.0 - 9.9"},
    "Severe anaemia":   {"M": "< 8",       "F": "< 8",       "P_W": "< 7.0"},
}


def classify_anaemia(hb, gender_value):
    normal_min, mild_min, mod_min = _CUTOFFS.get(gender_value, _CUTOFFS["F"])
    if hb >= normal_min: return "Normal"
    if hb >= mild_min:   return "Mild anaemia"
    if hb >= mod_min:    return "Moderate anaemia"
    return "Severe anaemia"


def who_threshold(gender_value):
    return _CUTOFFS.get(gender_value, _CUTOFFS["F"])[0]


class HbPredictor:
    def __init__(self, ckpt_path, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)

        self.tabular_cols = list(ckpt["tabular_cols"])
        self.n_tabular = int(ckpt["n_tabular"])
        self.hb_mean = float(ckpt["hb_mean"])
        self.hb_std = float(ckpt["hb_std"])
        self.model_type = ckpt.get("model_type", "multimodal_EfficientNet_B0")

        self.model = MultiModalHbNet(self.n_tabular).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

        # numeric norm: checkpoint -> override -> none
        embedded = ckpt.get("tabular_norm")
        if embedded:
            self.norm = {k: (float(v[0]), float(v[1])) for k, v in embedded.items()}
            self.norm_source = "checkpoint"
        elif NUMERIC_NORM_OVERRIDE:
            self.norm = {k: (float(v[0]), float(v[1])) for k, v in NUMERIC_NORM_OVERRIDE.items()}
            self.norm_source = "code"
        else:
            self.norm = {}
            self.norm_source = None
        self.norm_loaded = bool(self.norm)

        self.options = {p: [] for p in CATEGORICAL_PREFIXES}
        for c in self.tabular_cols:
            for p in CATEGORICAL_PREFIXES:
                if c.startswith(p + "_"):
                    self.options[p].append(c[len(p) + 1:])

    def build_tabular_vector(self, numeric, categorical):
        feat = {c: 0.0 for c in self.tabular_cols}
        for col, val in numeric.items():
            v = float(val)
            if col in self.norm:
                m, s = self.norm[col]
                v = (v - m) / (s if s else 1.0)
            if col in feat:
                feat[col] = v
        for prefix, val in categorical.items():
            key = f"{prefix}_{val}"
            if key in feat:
                feat[key] = 1.0
        return np.array([feat[c] for c in self.tabular_cols], dtype=np.float32)

    @torch.no_grad()
    def predict(self, cropped_pil, numeric, categorical):
        img_t = _eval_tfms(cropped_pil.convert("RGB")).unsqueeze(0).to(self.device)
        tab_t = torch.tensor(self.build_tabular_vector(numeric, categorical),
                             dtype=torch.float32).unsqueeze(0).to(self.device)
        pred_norm = self.model(img_t, tab_t)
        hb = float(pred_norm.item()) * self.hb_std + self.hb_mean
        gv = categorical.get("gender", "F")
        cls = classify_anaemia(hb, gv)
        return {"hb": hb, "threshold": who_threshold(gv), "anaemia_class": cls,
                "anemic": cls != "Normal", "gender_value": gv}