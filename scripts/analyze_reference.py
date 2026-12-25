#!/usr/bin/env python3
"""Analyze reference video using Gemini Flash and save style rules."""
import os
import sys
import json
import time
import glob

# Load .env manually
env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '.env')
env_vars = {}
if os.path.exists(env_path):
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                key, val = line.split('=', 1)
                env_vars[key.strip()] = val.strip()

for k, v in env_vars.items():
    os.environ[k] = v

GEMINI_API_KEY = os.environ.get('GEMINI_API_KEY_1') or os.environ.get('GEMINI_API_KEY')
if not GEMINI_API_KEY:
    print("ERROR: neither GEMINI_API_KEY_1 nor GEMINI_API_KEY found in .env")
    sys.exit(1)

from google import genai
from google.genai import types as genai_types
client = genai.Client(api_key=GEMINI_API_KEY)

# Find the .mp4 file inside reference/
mp4_files = glob.glob(os.path.join(os.path.dirname(__file__), '..', 'reference', '*.mp4'))
if not mp4_files:
    print("ERROR: No .mp4 files found in reference/")
    sys.exit(1)
REFERENCE_VIDEO = mp4_files[0]
print(f"Using reference video: {REFERENCE_VIDEO}")

print(f"Uploading reference video to Gemini...")

# Upload file to Gemini
uploaded = client.files.upload(
    file=REFERENCE_VIDEO,
    config={'display_name': 'clint-eastwood-reference'}
)
print(f"Uploaded file ID: {uploaded.name}")

# Wait for processing
print("Waiting for file processing...")
while uploaded.state.name == "PROCESSING":
    print("  ...")
    time.sleep(5)
    uploaded = client.files.get(name=uploaded.name)

if uploaded.state.name != "ACTIVE":
    print(f"ERROR: File not ACTIVE, state: {uploaded.state.name}")
    sys.exit(1)

print("File is ACTIVE, analyzing reference video (latest-model fallback ladder)...")

# Use the latest available Gemini that is not busy; fall back on 503 (high
# demand) or 429 (quota exhausted on this key). One upload is reused per model.
MODEL_CANDIDATES = ['gemini-3.8-flash', 'gemini-helium', 'gemini-3.5-flash-lite']
_file_uri = getattr(uploaded, 'uri', None) or f"https://generativelanguage.googleapis.com/{uploaded.name}"
response = None
_last_exc = None
used_model = None
for _model in MODEL_CANDIDATES:
    for _attempt in range(3):
        try:
            print(f"Analyzing with {_model} (attempt {_attempt + 1})...")
            response = client.models.generate_content(
                model=_model,
                contents=[
                genai_types.Part.from_uri(file_uri=_file_uri, mime_type='video/mp4'),
        "Analyze this reference video frame-by-frame and extract EXACT visual style rules for a Clint Eastwood documentary. Be very specific and precise. Focus on:",
        "1. Cut cadence: exact timing of visual cuts (3.5-5s fast cuts, when disclaimers appear, chapter pivots)",
        "2. Blurred-background Ken Burns photo framing: how photos are panned/zoomed with dark vignettes",
        "3. Split-screen comparisons: era/person split-screens with thin white borders",
        "4. Yellow/gold pill lower-thirds: exact colors (#F5B82E or similar), font, when they appear (person names, film titles, dollar milestones)",
        "5. Italic quote overlays: over darkened photos, formatting, when they appear",
        "6. Map callouts: U.S./California map styles, tan/brown colors, when geographic beats occur",
        "7. Audio-to-visual pacing: how narration audio maps to visual cuts and transitions",
        "8. Template/component types used, mapped to the real Remotion components: PunchInStatCounter/BigStatCounter (big number/stat beats), SplitChecklistPanel (checklists, comparisons, pros/cons), SilhouetteTerritoryMap (locations, territories, travel), AnnotatedBrollFrame (real photo/video b-roll with annotations), TranslucentZoneOverlay (photo with translucent text zone). For each, state what narration beat triggers it.",
        "9. Color themes: yellow (#FACC15/#F5B82E) vs yellow_pink (#FACC15/#FF2E93)",
        "10. Font sizes: headers 48-96px, body 28-36px, serif for legal/quote, bold for stats",
        "11. Transition mix: 70% snap / 20% cross-dissolve / 10% directional wipe",
        "12. Lower-third pill badge format: background color, text color, font weight",
        "13. QR code CTA placement: ~8-10 min mark and final 15s",
        "14. Full-screen graphic limits: <=25% runtime, never two back-to-back",
        "15. Map runtime: 8-22% of runtime (target ~15%)",
        "16. Hard reject terms: RED TAGS, LEGAL TRAP, INSURANCE TRAP, MASTER PLAN, VERIFIED, ANALYSIS, etc.",
        "17. Video quota: 45%+ .mp4 scenes with actual video from Pexels/Pixabay/Wikimedia",
        "18. Thumbnail format: must be .jpg/.png/.webp, never video path",
        "19. Kinetic text cards capped to 6 words",
        "20. GOMOTION_ROUTING_STRICT=1 promotes archetype-drift warnings into hard failures",
        "21. INFOGRAPHICS: catalog EVERY infographic/visual device in the reference with timestamp examples: stat counters (count-up animation, exact font size/color, highlight swipe), bar/line charts (axis style, draw-on animation, colors), timelines (layout, tick style), maps (projection, fill color, silhouette vs detailed, callout pins/labels, zoom/pan), comparison/split panels (divider style), checklist/dossier panels, quote cards (background dimming, serif italic), lower-third pills (exact hex, radius, placement), chapter/title cards. For each: when it appears (narration trigger), how long it stays, entrance animation, and how often per 10 minutes.",
        "22. FOOTAGE SELECTION RULES: when does the reference use (a) real motion video, (b) a still photo with Ken Burns zoom, (c) an infographic instead of footage, (d) a map? What subject/era/location specificity does footage need (exact person, exact place, correct country/era)? What gets rejected (generic stock, wrong landmark/country, abstract filler)?",
        "23. VISUAL HIERARCHY: background treatment behind infographics (dimming %, blur, vignette), foreground card treatment (fill, border, shadow, corner radius), z-order of text vs image, safe margins.",
        "24. COLOR & TYPE FOR INFOGRAPHICS: exact hex for chart fills, positive/negative colors, gridlines, labels; header/stat/label font sizes and weights observed.",
        "25. PACING OF GRAPHICS: infographic hold time, count-up/draw-on duration, how long before cutting back to footage; graphics share of runtime.",
        "\nProvide the output as a structured JSON rules object with exact hex colors, timing ranges, and format specifications that can be directly merged into STYLE_BLUEPRINT.md and the episode manifest.json."
                ],
                config={'temperature': 0.1, 'max_output_tokens': 16384}
            )
            used_model = _model
            break
        except Exception as _e:
            _last_exc = _e
            _busy = any(code in str(_e) for code in ('503', '429', 'RESOURCE_EXHAUSTED', 'UNAVAILABLE'))
            print(f"{_model} attempt {_attempt + 1} failed ({type(_e).__name__}: {str(_e)[:150]})")
            if not _busy:
                raise
            time.sleep(2 ** _attempt)
    if response is not None:
        break
    print(f"{_model} unavailable; falling back to next latest model...")
if response is None:
    raise _last_exc
print(f"Analysis completed with {used_model}")

print("\n=== ANALYSIS RESPONSE ===")
print(response.text)

# Save raw analysis
output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'build')
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, 'style_analysis.json')
with open(output_path, 'w') as f:
    json.dump({"model": used_model, "source_video": REFERENCE_VIDEO, "raw_response": response.text}, f, indent=2)
print(f"\nSaved raw analysis to: {output_path}")

# Try to parse JSON from response
try:
    start = response.text.index('{')
    end = response.text.rindex('}') + 1
    rules = json.loads(response.text[start:end])
    parsed_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'build')
    os.makedirs(parsed_dir, exist_ok=True)
    parsed_path = os.path.join(parsed_dir, 'inferred_rules.json')
    with open(parsed_path, 'w') as f:
        json.dump(rules, f, indent=2)
    print(f"Parsed rules saved to: {parsed_path}")
    
    # Append rules to STYLE_BLUEPRINT.md
    rules_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'STYLE_BLUEPRINT.md')
    with open(rules_path, 'a') as f:
        f.write('\n\n# Inferred Style Rules from Gemini Analysis\n')
        for key, value in rules.items():
            f.write(f'\n## {key}\n```json\n{json.dumps(value, indent=2)}\n```\n')
    print(f"Rules appended to: {rules_path}")
except Exception as e:
    print(f"Could not parse JSON from response: {e}")

# Delete uploaded file from Gemini servers
print("Deleting uploaded file from Gemini servers...")
try:
    delete_response = client.files.delete(name=uploaded.name)
    print(f"Delete response: {delete_response}")
    print("File successfully deleted from Gemini servers.")
except Exception as e:
    print(f"Warning: Could not delete file: {e}")

print("\nDone!")