"""UI helpers: logo, theme CSS, and bundled sample patients."""

APP_NAME = "HemoScan"
APP_TAGLINE = "Non-Invasive Hemoglobin & Anaemia Screening"

LOGO_SVG = """
<svg width="96" height="96" viewBox="0 0 96 96" fill="none" xmlns="http://www.w3.org/2000/svg">
  <circle cx="48" cy="48" r="46" fill="#fde2e2" stroke="#c0392b" stroke-width="3"/>
  <path d="M48 20 C48 20 32 42 32 56 a16 16 0 0 0 32 0 C64 42 48 20 48 20 Z" fill="#c0392b"/>
  <ellipse cx="48" cy="58" rx="11" ry="6" fill="#ffffff" opacity="0.85"/>
  <circle cx="48" cy="58" r="3.4" fill="#7b1f1f"/>
</svg>
"""

def logo_html(size=96):
    return LOGO_SVG.replace('width="96"', f'width="{size}"').replace('height="96"', f'height="{size}"')

THEME_CSS = """
<style>
section[data-testid="stSidebar"] { background: #0e2233; }
section[data-testid="stSidebar"] * { color: #e8eef4 !important; }
.hs-card { background: #ffffff; border: 1px solid #e6e9ee; border-radius: 14px;
           padding: 18px 20px; box-shadow: 0 1px 4px rgba(0,0,0,0.05); height: 100%; }
.hs-card h4 { margin: 0 0 6px 0; color: #1f4e79; }
.hs-card p  { margin: 0; color: #555; font-size: 0.92rem; }
.hs-hero { text-align:center; padding: 8px 0 2px 0; }
.hs-hero h1 { margin: 6px 0 0 0; color:#1f4e79; }
.hs-hero p  { color:#667; margin: 2px 0 0 0; }
.class-badge { border-radius: 12px; padding: 14px 18px; font-size: 1.25rem; font-weight: 700; }
</style>
"""

# Sample patients (demographics + a bundled demo image).
# NOTE: the images in samples/ are SYNTHETIC demos for UI testing, not real patients.
SAMPLE_PATIENTS = {
    "Sample 1 — female, redder eyelid": {
        "age": 28, "body_weight_kg": 52.0, "height_cm": 156.0,
        "gender": "F", "complexion": "Medium", "lighting": "Tube light",
        "religion": "Hindu", "race": "Bengali",
        "image": "samples/sample_patient_1.jpg",
    },
    "Sample 2 — pregnant, paler eyelid": {
        "age": 31, "body_weight_kg": 61.0, "height_cm": 160.0,
        "gender": "P_W", "complexion": "Dark", "lighting": "Tube light",
        "religion": "Muslim", "race": "Rajbanshi",
        "image": "samples/sample_patient_2.jpg",
    },
}