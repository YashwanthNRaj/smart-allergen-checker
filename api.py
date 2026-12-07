"""
Starlette + Uvicorn Backend API for Smart Product Label & Allergen Checker
Serves the React 3D Hero + Workspace UI and exposes the full local OpenCV / Tesseract / SQLite / ML Engine.
Seshadripuram Institute of Technology, Mysuru - AIML Miniproject (BCS586)
"""

import asyncio
import base64
from datetime import datetime
import io
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

PROJECT_ROOT = Path(__file__).parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.allergen_matcher import AllergenMatcher
from src.barcode_service import BarcodeService
from src.database import AllergenDatabase
from src.evaluator import ProjectEvaluator
from src.expiry_detector import ExpiryDetector
from src.ml_classifier import ClassicalAllergenMLClassifier
from src.ocr_engine import OCREngine
from src.preprocessor import LabelPreprocessor
from src.report_generator import ReportGenerator

db = AllergenDatabase()
ocr_engine = OCREngine()
ml_classifier = ClassicalAllergenMLClassifier()
matcher = AllergenMatcher(taxonomy_data=db.get_taxonomy())
_benchmark_cache: Optional[Dict[str, Any]] = None

# Register HEIF/HEIC support with Pillow once at startup. iPhones commonly save
# label photos in this format, but OpenCV cannot decode it directly.
register_heif_opener()

SAMPLES_DIR = PROJECT_ROOT / "data" / "sample_labels"
BARCODES_DIR = PROJECT_ROOT / "data" / "sample_barcodes"
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"

SAMPLE_CATALOG = [
    {"id": "01", "title": "Choco-Chip Cookies (Wheat, Whey, Caseinate, Soy)", "filename": "1_choco_biscuit_dairy_soy.png"},
    {"id": "02", "title": "Pro-Crunch Protein Bar (Peanuts, Almond Butter Trap)", "filename": "2_peanut_almond_bar.png"},
    {"id": "03", "title": "Nature Pure Dried Mango (Allergen-Free)", "filename": "3_safe_organic_mango.png"},
    {"id": "04", "title": "Blurry & Noisy Label ('Unable to Verify' Gate)", "filename": "4_degraded_blurry_label.png"},
    {"id": "05", "title": "Multigrain Bread (Wheat, Barley, Sesame + Expired)", "filename": "5_expired_artisan_bread.png"},
    {"id": "06", "title": "Noir 85% Dark Chocolate (Dark Wrapper + Cocoa Butter)", "filename": "6_dark_chocolate_cocoa_butter.png"},
    {"id": "07", "title": "Oat & Coconut Blend (Tilted -9.5° + Gluten-Free Trap)", "filename": "7_skewed_oat_milk_gluten_free.png"},
    {"id": "08", "title": "Mysuru Royal Kaju Mixture (Maida, Ghee, Kaju, INS 220)", "filename": "8_indian_namkeen_regional.png"},
    {"id": "09", "title": "Deli Mayo & Tahini (Shadow + Ovalbumin, Mustard)", "filename": "9_uneven_shadow_egg_mustard.png"},
    {"id": "10", "title": "Partial Torn Package (Cropped -> 'Unable to Verify')", "filename": "10_cropped_partial_label.png"},
    {"id": "11", "title": "Velvet Protein Shake (Low Contrast + -14° Tilt)", "filename": "11_low_contrast_tilted_casein.png"},
    {"id": "12", "title": "Bangkok Tom Yum Base (Crustaceans, Fish, Soy)", "filename": "12_seafood_broth_fuzzy_ocr.png"},
]

SAMPLE_BARCODES = [
    {"code": "3017620422003", "title": "Nutella Hazelnut Spread (3017620422003)", "filename": "nutella_3017620422003.png"},
    {"code": "5000159461122", "title": "Snickers Chocolate Bar (5000159461122)", "filename": "snickers_5000159461122.png"},
    {"code": "8901063019126", "title": "Britannia Good Day Cashew (8901063019126)", "filename": "britannia_goodday_8901063019126.png"},
]


def _encode_img_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _encode_history_thumbnail(img: np.ndarray, max_width: int = 720) -> str:
    if img is None or img.size == 0:
        return ""
    h, w = img.shape[:2]
    thumb = img
    if w > max_width:
        new_h = max(1, int(round(h * (max_width / float(w)))))
        thumb = cv2.resize(img, (max_width, new_h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


_FOOD_HEADER_RE = re.compile(
    r"\b(?:ingredients?|nutrition(?:al)?\s*(?:facts?|information|value)|serving\s*size|"
    r"calories|energy|carbohydrate|protein|dietary\s*fib(?:er|re)|saturated\s*fat|trans\s*fat|"
    r"fssai|best\s*before|use\s*by|net\s*(?:wt|weight)|allergy\s*advice|may\s*contain|"
    r"contains\s*:|free\s*from|gluten[\s-]*free|dairy[\s-]*free)\b",
    re.IGNORECASE,
)

_FOOD_INGREDIENT_RE = re.compile(
    r"\b(?:sugar|salt|water|flour|maida|wheat|oil|palm|butter|ghee|milk|whey|casein|caseinate|"
    r"lactose|soy|soya|lecithin|peanut|arachis|moongphali|almond|cashew|kaju|hazelnut|walnut|"
    r"pistachio|pecan|egg|ovalbumin|albumin|fish|shrimp|prawn|crustacean|sesame|tahini|mustard|"
    r"barley|oat|oats|rice|corn|maize|buckwheat|coconut|cocoa|chocolate|mango|apple|banana|"
    r"starch|syrup|glucose|fructose|maltose|dextrose|maltodextrin|yeast|vinegar|citric\s*acid|"
    r"sodium|potassium|calcium|emulsifier|preservative|stabilizer|thickener|sweetener|"
    r"spices|spice|masala|turmeric|chili|chilli|pepper|garlic|onion|ginger|vanilla|extract|"
    r"powder|flavour|flavor|vitamin|taurine|caffeine|erythritol|sucralose|ins\s*\d{3}|e\d{3})\b",
    re.IGNORECASE,
)


_FOOD_STEM_RE = re.compile(
    r"(?:ingred|nutrit|serving|calori|energy|carbohydr|protein|saturat|trans\s*fat|"
    r"cholester|dietary\s*fib|fssai|best\s*befor|net\s*wt|may\s*contain|allergy\s*advice|"
    r"casein|whey|lactose|gluten|wheat|maida|soy|soya|peanut|almond|cashew|sesame|"
    r"mustard|sugar|sodium|flour|palm\s*oil|vegetable\s*oil|cocoa|chocolate|wafer|"
    r"biscuit|snack|kcal|emulsifier|preservative|maltodextrin|dextrose|ins\s*\d{3})",
    re.IGNORECASE,
)


def _is_food_label_text(extracted_text: str, analysis: Dict[str, Any], avg_confidence: float = 100.0) -> bool:
    """Return True if OCR text or matches indicate a food label / ingredient list."""
    if (
        analysis.get("matched_categories")
        or analysis.get("precautionary_categories")
        or analysis.get("detected_formulas")
        or analysis.get("contradictions")
    ):
        return True
    text = extracted_text or ""
    if _FOOD_HEADER_RE.search(text):
        return True
    distinct_food_terms = {m.group(0).lower() for m in _FOOD_INGREDIENT_RE.finditer(text)}
    if len(distinct_food_terms) >= 2:
        return True
    stem_hits = {m.group(0).lower() for m in _FOOD_STEM_RE.finditer(text)}
    if len(stem_hits) >= 2 or (avg_confidence < 60.0 and len(stem_hits) >= 1):
        return True
    return False


def _decode_uploaded_image(raw_bytes: bytes) -> Any:
    if not raw_bytes:
        return None
    try:
        pil_img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_bytes))).convert("RGB")
        return LabelPreprocessor.pil_to_cv(pil_img)
    except Exception:
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        if arr.size == 0:
            return None
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _load_cv_from_form(form: Any, default_sample: str = "1_choco_biscuit_dairy_soy.png") -> tuple:
    upload_file = form.get("file")
    sample_filename = form.get("sample_filename")

    if upload_file is not None and hasattr(upload_file, "read"):
        raw_bytes = upload_file.file.read()
        raw_cv = _decode_uploaded_image(raw_bytes)
        if raw_cv is None:
            return None, "", ""
        name = getattr(upload_file, "filename", "Uploaded Label") or "Uploaded Label"
        return raw_cv, name, "Image Upload"

    fname = Path(str(sample_filename or default_sample)).name
    path = SAMPLES_DIR / fname
    if not path.exists():
        return None, "", ""
    raw_cv = cv2.imread(str(path))
    match_meta = next((s for s in SAMPLE_CATALOG if s["filename"] == fname), None)
    name = match_meta["title"] if match_meta else fname
    return raw_cv, name, "Preset Sample"


async def health(request: Request) -> JSONResponse:
    return JSONResponse({"status": "ok", "service": "VeriLabel / Smart Allergen Checker"})


async def get_allergens(request: Request) -> JSONResponse:
    counts = db.get_synonym_counts()
    categories = [
        {"key": k, "name": v, "synonym_count": counts.get(k, 0)}
        for k, v in matcher.get_available_allergens(include_regional=True).items()
    ]
    return JSONResponse({
        "categories": categories,
        "profiles": db.list_profiles(),
        "total_synonyms": sum(counts.values())
    })


async def save_profile(request: Request) -> JSONResponse:
    payload = await request.json()
    name = str(payload.get("name", "")).strip()
    allergens = payload.get("allergens", [])
    custom_keywords = payload.get("custom_keywords", [])
    ok = db.save_profile(name, allergens, custom_keywords)
    if not ok:
        return JSONResponse({"error": "Profile name is required."}, status_code=400)
    return JSONResponse({"saved": True, "profiles": db.list_profiles()})


async def get_samples(request: Request) -> JSONResponse:
    items = [s for s in SAMPLE_CATALOG if (SAMPLES_DIR / s["filename"]).exists()]
    barcodes = [b for b in SAMPLE_BARCODES if (BARCODES_DIR / b["filename"]).exists()]
    return JSONResponse({"samples": items, "barcodes": barcodes})


async def get_sample_image(request: Request) -> Response:
    fname = Path(request.path_params["filename"]).name
    target = SAMPLES_DIR / fname
    if not target.exists():
        return JSONResponse({"error": "Sample not found"}, status_code=404)
    return FileResponse(str(target), media_type="image/png")


async def scan_label(request: Request) -> JSONResponse:
    form = await request.form()
    allergens_raw = form.get("allergens", '["milk","peanuts","tree_nuts","eggs","soy"]')
    custom_raw = form.get("custom_keywords", "[]")
    enable_fuzzy = str(form.get("enable_fuzzy", "true")).lower() == "true"
    enable_expiry = str(form.get("enable_expiry", "true")).lower() == "true"
    show_all_boxes = str(form.get("show_all_boxes", "false")).lower() == "true"
    fuzzy_threshold = float(form.get("fuzzy_threshold", 84.0))
    source_override = str(form.get("source_type", "")).strip()
    profile_name = str(form.get("profile_name", "")).strip()

    try:
        active_allergens: List[str] = json.loads(str(allergens_raw))
    except Exception:
        active_allergens = ["milk", "peanuts", "tree_nuts", "eggs", "soy"]

    try:
        custom_keywords: List[str] = json.loads(str(custom_raw))
    except Exception:
        custom_keywords = []

    upload_file = form.get("file")
    sample_filename = form.get("sample_filename")

    raw_cv = None
    product_name = "Uploaded Label"
    source_type = source_override or "Image Upload"

    if upload_file is not None and hasattr(upload_file, "read"):
        raw_bytes = await upload_file.read()
        raw_cv = _decode_uploaded_image(raw_bytes)
        if raw_cv is None:
            return JSONResponse(
                {"error": "Unsupported or unreadable image format. Please upload a PNG, JPG, WEBP, or HEIC image."},
                status_code=400,
            )
        product_name = getattr(upload_file, "filename", "Uploaded Label") or "Uploaded Label"
    elif sample_filename:
        fname = Path(str(sample_filename)).name
        path = SAMPLES_DIR / fname
        if not path.exists():
            return JSONResponse({"error": "Sample label not found"}, status_code=404)
        raw_cv = cv2.imread(str(path))
        match_meta = next((s for s in SAMPLE_CATALOG if s["filename"] == fname), None)
        product_name = match_meta["title"] if match_meta else fname
        source_type = source_override or "Preset Sample"
    else:
        return JSONResponse({"error": "Provide an uploaded image file or sample_filename."}, status_code=400)

    canonical_bgr, candidates, quality_stats = await asyncio.to_thread(LabelPreprocessor.prepare_ocr_bundle, raw_cv)
    ocr_res, raw_gray_ocr = await asyncio.gather(
        asyncio.to_thread(ocr_engine.extract_best, candidates, quality_stats),
        asyncio.to_thread(ocr_engine.extract_data, candidates["raw_gray"]),
    )

    # Formulae contain digits/subscripts that depress ordinary word confidence.
    # Use the formula-aware safety metric when available, while preserving the
    # raw average in the response for transparent inspection.
    safety_confidence = float(ocr_res.get("safety_confidence", ocr_res["avg_confidence"]))
    low_conf_gate = safety_confidence < 60.0
    ocr_uncertain = ocr_res["is_uncertain"] or low_conf_gate or (not quality_stats["is_viable"])
    confidence_label = "Formula-aware OCR confidence" if ocr_res.get("formula_heavy") else "Average OCR confidence"
    extra_reasons = [f"{confidence_label} ({safety_confidence}%) is below 60% threshold"] if (low_conf_gate and not ocr_res["is_uncertain"]) else []
    uncertain_reasons = list(dict.fromkeys(ocr_res["uncertain_reasons"] + extra_reasons + quality_stats["issues"]))

    analysis = matcher.analyze(
        extracted_text=ocr_res["full_text"],
        active_allergen_keys=active_allergens,
        custom_keywords=custom_keywords,
        enable_fuzzy=enable_fuzzy,
        fuzzy_threshold=fuzzy_threshold,
        ocr_uncertain=ocr_uncertain,
        uncertain_reasons=uncertain_reasons
    )

    combined_ocr_text = f"{ocr_res['full_text']} {raw_gray_ocr.get('full_text', '')}".strip()
    if (
        upload_file is not None
        and (not ocr_uncertain)
        and (not _is_food_label_text(combined_ocr_text, analysis, safety_confidence))
    ):
        return JSONResponse(
            {
                "error": "This image does not appear to be a food label or ingredient list. Please upload a clear photo of food packaging ingredients."
            },
            status_code=400,
        )

    date_res = (
        ExpiryDetector.detect_dates(ocr_res["full_text"])
        if enable_expiry
        else {"status": "SKIPPED", "status_message": "Expiry check disabled", "expiry_date": None, "mfd_date": None, "date_highlight_tokens": []}
    )

    evidence_bgr = ocr_engine.draw_evidence_boxes(
        canonical_bgr=canonical_bgr,
        tokens=ocr_res["tokens"],
        flagged_words=analysis["flagged_words"],
        precautionary_words=analysis["precautionary_words"],
        expiry_words=date_res.get("date_highlight_tokens", []),
        show_all_verified=show_all_boxes
    )

    # Build interactive SVG bounding box descriptors mapped to Tesseract canonical coordinates
    allergen_idxs = OCREngine._build_flagged_token_indices(ocr_res["tokens"], analysis["flagged_words"])
    prec_idxs = OCREngine._build_flagged_token_indices(ocr_res["tokens"], analysis["precautionary_words"])
    exp_idxs = OCREngine._build_flagged_token_indices(ocr_res["tokens"], date_res.get("date_highlight_tokens", []))
    formula_idxs = set(ocr_res.get("formula_token_indices", []))

    token_boxes = []
    for idx, tok in enumerate(ocr_res["tokens"]):
        b = tok["bbox"]
        kind = "normal"
        if idx in allergen_idxs:
            kind = "allergen"
        elif idx in prec_idxs:
            kind = "precautionary"
        elif idx in exp_idxs:
            kind = "date"
        elif idx in formula_idxs:
            kind = "formula"
        elif tok["confidence"] < 60.0:
            kind = "uncertain"

        token_boxes.append({
            "id": idx,
            "word": tok["word"],
            "clean_word": tok["clean_word"],
            "x": b["left"],
            "y": b["top"],
            "width": b["width"],
            "height": b["height"],
            "confidence": round(tok["confidence"], 1),
            "kind": kind,
        })

    # Add formula-specific OCR boxes only when the main text pass did not
    # already provide an overlapping formula box. This makes formula evidence
    # visible without drawing duplicate outlines over the same notation.
    def _iou(a: Dict[str, int], b: Dict[str, int]) -> float:
        left = max(a["left"], b["left"])
        top = max(a["top"], b["top"])
        right = min(a["left"] + a["width"], b["left"] + b["width"])
        bottom = min(a["top"] + a["height"], b["top"] + b["height"])
        if right <= left or bottom <= top:
            return 0.0
        intersection = (right - left) * (bottom - top)
        union = a["width"] * a["height"] + b["width"] * b["height"] - intersection
        return intersection / union if union else 0.0

    next_formula_id = len(token_boxes)
    existing_formula_boxes = [
        {"left": box["x"], "top": box["y"], "width": box["width"], "height": box["height"]}
        for box in token_boxes
        if box["kind"] == "formula"
    ]
    for formula in ocr_res.get("formula_boxes", []):
        bbox = formula.get("bbox") or {}
        if not all(key in bbox for key in ("left", "top", "width", "height")):
            continue
        if any(_iou(bbox, existing) >= 0.45 for existing in existing_formula_boxes):
            continue
        token_boxes.append({
            "id": next_formula_id,
            "word": formula.get("formula") or formula.get("raw_formula") or "Formula",
            "clean_word": formula.get("formula") or formula.get("raw_formula") or "Formula",
            "x": int(bbox["left"]),
            "y": int(bbox["top"]),
            "width": int(bbox["width"]),
            "height": int(bbox["height"]),
            "confidence": round(float(formula.get("confidence", 0.0)), 1),
            "kind": "formula",
        })
        existing_formula_boxes.append(bbox)
        next_formula_id += 1

    img_h, img_w = canonical_bgr.shape[:2]

    highlighted_html = AllergenMatcher.render_highlighted_html(
        extracted_text=analysis["zones"]["cleaned_text"],
        flagged_words=analysis["flagged_words"],
        precautionary_words=analysis["precautionary_words"],
        low_conf_words=ocr_res.get("low_conf_words", [])
    )

    ml_probs = ml_classifier.predict_probabilities(
        analysis["zones"].get("ingredients_text") or ocr_res["full_text"],
        active_allergens
    )

    confs = [t["confidence"] for t in ocr_res.get("tokens", [])]
    bins = [(0, 40, "0-40%"), (40, 58, "40-58%"), (58, 75, "58-75%"), (75, 90, "75-90%"), (90, 101, "90-100%")]
    conf_hist = [
        {"range": label, "count": sum(1 for c in confs if lo <= c < hi)}
        for lo, hi, label in bins
    ]

    stages = LabelPreprocessor.get_pipeline_stages(raw_cv)
    stages_b64 = [{"title": k, "image": _encode_img_b64(v)} for k, v in stages.items()]
    threshold_img = stages.get("Adaptive Threshold", candidates.get("adaptive"))

    chemical_formulas = ocr_res.get("chemical_formulas", analysis.get("chemical_formulas", []))
    ocr_stats_payload = {
        "full_text": ocr_res["full_text"],
        "total_words": ocr_res["total_words"],
        "avg_confidence": safety_confidence,
        "raw_avg_confidence": ocr_res["avg_confidence"],
        "formula_aware_confidence": ocr_res.get("formula_aware_confidence", ocr_res["avg_confidence"]),
        "confidence_label": "Formula-aware OCR confidence" if ocr_res.get("formula_heavy") else "OCR confidence",
        "median_confidence": ocr_res["median_confidence"],
        "low_conf_count": ocr_res["low_conf_count"],
        "selected_variant": ocr_res.get("selected_variant", "deskewed_clahe"),
        "chemical_formula_count": len(chemical_formulas),
        "is_uncertain": ocr_uncertain,
    }

    scan_id = db.log_scan(
        source_type=source_type,
        product_name=product_name,
        engine_mode="Rule+Fuzzy" if enable_fuzzy else "Exact-Rule",
        verdict=analysis["verdict"],
        matched_categories=[m["category_name"] for m in analysis["matches"]],
        matched_terms=[m["matched_term"] for m in analysis["matches"]],
        precautionary_count=len(analysis["precautionary"]),
        ocr_avg_conf=safety_confidence,
        quality_score=quality_stats["score"],
        expiry_date=date_res.get("expiry_date"),
        expiry_status=date_res.get("status"),
        summary=analysis.get("summary"),
        profile_name=profile_name,
        active_allergens=active_allergens,
        custom_keywords=custom_keywords,
        fuzzy_threshold=fuzzy_threshold,
        matches=analysis["matches"],
        precautionary=analysis["precautionary"],
        contradictions=analysis["contradictions"],
        uncertainty_reasons=analysis["uncertainty_reasons"],
        chemical_formulas=chemical_formulas,
        extracted_text=ocr_res["full_text"],
        cleaned_text=analysis["zones"].get("cleaned_text", ""),
        zones=analysis["zones"],
        ocr_stats=ocr_stats_payload,
        quality_stats=quality_stats,
        date_stats=date_res,
        ml_probs=ml_probs,
        evidence_image_b64=_encode_history_thumbnail(evidence_bgr),
        highlighted_html=highlighted_html,
        token_boxes=token_boxes,
        image_width=int(img_w),
        image_height=int(img_h),
        original_image_b64=_encode_history_thumbnail(canonical_bgr),
    )

    return JSONResponse({
        "scan_id": scan_id,
        "product_name": product_name,
        "verdict": analysis["verdict"],
        "status_color": analysis["status_color"],
        "summary": analysis["summary"],
        "matches": analysis["matches"],
        "precautionary": analysis["precautionary"],
        "contradictions": analysis["contradictions"],
        "uncertainty_reasons": analysis["uncertainty_reasons"],
        "flagged_words": analysis["flagged_words"],
        "precautionary_words": analysis["precautionary_words"],
        "zones": analysis["zones"],
        "chemical_formulas": chemical_formulas,
        "highlighted_html": highlighted_html,
        "date_stats": date_res,
        "quality_stats": quality_stats,
        "image_width": int(img_w),
        "image_height": int(img_h),
        "token_boxes": token_boxes,
        "ocr_stats": ocr_stats_payload,
        "raw_ocr_stats": {
            "total_words": raw_gray_ocr["total_words"],
            "avg_confidence": raw_gray_ocr["avg_confidence"],
            "median_confidence": raw_gray_ocr["median_confidence"],
            "low_conf_count": raw_gray_ocr["low_conf_count"],
        },
        "conf_hist": conf_hist,
        "pipeline_stages": stages_b64,
        "ml_probs": ml_probs,
        "original_image": _encode_img_b64(canonical_bgr),
        "threshold_image": _encode_img_b64(threshold_img),
        "evidence_image": _encode_img_b64(evidence_bgr)
    })


async def reverify_text(request: Request) -> JSONResponse:
    payload = await request.json()
    text = payload.get("text", "")
    active_allergens = payload.get("allergens", ["milk", "peanuts", "tree_nuts", "eggs", "soy"])
    custom_keywords = payload.get("custom_keywords", [])
    enable_fuzzy = bool(payload.get("enable_fuzzy", True))
    fuzzy_threshold = float(payload.get("fuzzy_threshold", 84.0))
    ocr_uncertain = bool(payload.get("ocr_uncertain", False))
    uncertain_reasons = payload.get("uncertain_reasons", [])
    log_history = bool(payload.get("log_history", False))
    source_type = str(payload.get("source_type", "Manual Text Check")).strip() or "Manual Text Check"
    product_name = str(payload.get("product_name", "Manual Ingredient Check")).strip() or "Manual Ingredient Check"
    profile_name = str(payload.get("profile_name", "")).strip()

    analysis = matcher.analyze(
        extracted_text=text,
        active_allergen_keys=active_allergens,
        custom_keywords=custom_keywords,
        enable_fuzzy=enable_fuzzy,
        fuzzy_threshold=fuzzy_threshold,
        ocr_uncertain=ocr_uncertain,
        uncertain_reasons=uncertain_reasons
    )
    highlighted_html = AllergenMatcher.render_highlighted_html(
        extracted_text=analysis["zones"]["cleaned_text"],
        flagged_words=analysis["flagged_words"],
        precautionary_words=analysis["precautionary_words"]
    )
    date_res = ExpiryDetector.detect_dates(text)
    chemical_formulas = analysis.get("chemical_formulas", [])

    scan_id = None
    if log_history and str(text).strip():
        word_count = len(str(text).strip().split())
        ocr_stats_payload = {
            "full_text": text,
            "total_words": word_count,
            "avg_confidence": 100.0,
            "raw_avg_confidence": 100.0,
            "formula_aware_confidence": 100.0,
            "confidence_label": "Direct text verification",
            "median_confidence": 100.0,
            "low_conf_count": 0,
            "selected_variant": "direct_text",
            "chemical_formula_count": len(chemical_formulas),
            "is_uncertain": ocr_uncertain,
        }
        quality_stats_payload = {"score": 100, "status": "Direct Text", "issues": []}
        ml_probs = ml_classifier.predict_probabilities(
            analysis["zones"].get("ingredients_text") or text,
            active_allergens
        )
        scan_id = db.log_scan(
            source_type=source_type,
            product_name=product_name,
            engine_mode="Rule+Fuzzy" if enable_fuzzy else "Exact-Rule",
            verdict=analysis["verdict"],
            matched_categories=[m["category_name"] for m in analysis["matches"]],
            matched_terms=[m["matched_term"] for m in analysis["matches"]],
            precautionary_count=len(analysis["precautionary"]),
            ocr_avg_conf=100.0,
            quality_score=100,
            expiry_date=date_res.get("expiry_date"),
            expiry_status=date_res.get("status"),
            summary=analysis.get("summary"),
            profile_name=profile_name,
            active_allergens=active_allergens,
            custom_keywords=custom_keywords,
            fuzzy_threshold=fuzzy_threshold,
            matches=analysis["matches"],
            precautionary=analysis["precautionary"],
            contradictions=analysis["contradictions"],
            uncertainty_reasons=analysis["uncertainty_reasons"],
            chemical_formulas=chemical_formulas,
            extracted_text=text,
            cleaned_text=analysis["zones"].get("cleaned_text", ""),
            zones=analysis["zones"],
            ocr_stats=ocr_stats_payload,
            quality_stats=quality_stats_payload,
            date_stats=date_res,
            ml_probs=ml_probs,
            highlighted_html=highlighted_html,
        )

    return JSONResponse({
        "scan_id": scan_id,
        "verdict": analysis["verdict"],
        "summary": analysis["summary"],
        "matches": analysis["matches"],
        "precautionary": analysis["precautionary"],
        "contradictions": analysis["contradictions"],
        "flagged_words": analysis["flagged_words"],
        "precautionary_words": analysis["precautionary_words"],
        "zones": analysis["zones"],
        "chemical_formulas": chemical_formulas,
        "highlighted_html": highlighted_html,
        "date_stats": date_res
    })


def _log_barcode_scan(
    *,
    source_type: str,
    code: str,
    prod: Dict[str, Any],
    analysis: Any,
    active_allergens: List[str],
    custom_keywords: List[str],
    profile_name: str,
    annotated_img: Any = None,
) -> int:
    ing = prod.get("ingredients_text") or ""
    prod_title = f"{prod.get('product_name') or 'Barcode Product'} ({code})"
    verdict = analysis["verdict"] if analysis else "UNABLE_TO_VERIFY"
    matches = analysis["matches"] if analysis else []
    precautionary = analysis["precautionary"] if analysis else []
    contradictions = analysis["contradictions"] if analysis else []
    uncertainty_reasons = (
        analysis["uncertainty_reasons"]
        if analysis
        else ["No ingredient text reported in barcode catalog for this SKU."]
    )
    chemical_formulas = analysis.get("chemical_formulas", []) if analysis else []
    zones = analysis["zones"] if analysis else {}
    summary = (
        analysis.get("summary")
        if analysis
        else "Product metadata retrieved from barcode catalog, but no ingredient list was available to verify."
    )
    ml_probs = ml_classifier.predict_probabilities(ing, active_allergens) if ing else {}
    return db.log_scan(
        source_type=source_type,
        product_name=prod_title,
        engine_mode="Barcode+Rule+Fuzzy",
        verdict=verdict,
        matched_categories=[m["category_name"] for m in matches],
        matched_terms=[m["matched_term"] for m in matches],
        precautionary_count=len(precautionary),
        ocr_avg_conf=100.0 if ing else None,
        quality_score=100 if ing else None,
        summary=summary,
        profile_name=profile_name,
        active_allergens=active_allergens,
        custom_keywords=custom_keywords,
        matches=matches,
        precautionary=precautionary,
        contradictions=contradictions,
        uncertainty_reasons=uncertainty_reasons,
        chemical_formulas=chemical_formulas,
        extracted_text=ing,
        cleaned_text=zones.get("cleaned_text", ing),
        zones=zones,
        ocr_stats={
            "full_text": ing,
            "total_words": len(ing.split()),
            "avg_confidence": 100.0 if ing else 0.0,
            "selected_variant": "barcode_catalog",
            "chemical_formula_count": len(chemical_formulas),
            "is_uncertain": not bool(ing),
        },
        quality_stats={"score": 100, "status": "Barcode Catalog", "issues": []},
        ml_probs=ml_probs,
        evidence_image_b64=_encode_history_thumbnail(annotated_img) if annotated_img is not None else "",
    )


async def decode_barcode_image(request: Request) -> JSONResponse:
    form = await request.form()
    upload_file = form.get("file")
    sample_bc = form.get("sample_barcode_filename")
    allergens_raw = form.get("allergens", '["milk","peanuts","tree_nuts","eggs","soy"]')
    custom_raw = form.get("custom_keywords", "[]")
    profile_name = str(form.get("profile_name", "")).strip()
    try:
        active_allergens: List[str] = json.loads(str(allergens_raw))
    except Exception:
        active_allergens = ["milk", "peanuts", "tree_nuts", "eggs", "soy"]
    try:
        custom_keywords: List[str] = json.loads(str(custom_raw))
    except Exception:
        custom_keywords = []

    bgr = None
    if upload_file is not None and hasattr(upload_file, "read"):
        raw_bytes = await upload_file.read()
        bgr = _decode_uploaded_image(raw_bytes)
        if bgr is None:
            return JSONResponse(
                {"error": "Unsupported or unreadable barcode image format. Please upload a PNG, JPG, WEBP, or HEIC image."},
                status_code=400,
            )
    elif sample_bc:
        target = BARCODES_DIR / Path(str(sample_bc)).name
        if target.exists():
            bgr = cv2.imread(str(target))

    if bgr is None:
        return JSONResponse({"error": "No valid barcode image provided."}, status_code=400)

    code, annotated = BarcodeService.detect_barcode_from_image(bgr)
    preview_img = annotated if annotated is not None else bgr
    image_height, image_width = preview_img.shape[:2]
    if not code:
        return JSONResponse({
            "decoded": None,
            "annotated_image": _encode_img_b64(bgr),
            "image_width": int(image_width),
            "image_height": int(image_height),
            "message": "Could not detect an EAN-13 or UPC-A barcode in this image. Use a sharp, straight-on photo with the full barcode visible.",
        })

    prod = await asyncio.to_thread(BarcodeService.lookup_product, code, allow_network=True)
    ing = prod.get("ingredients_text") or "" if prod.get("status") == "success" else ""
    analysis = matcher.analyze(
        extracted_text=ing,
        active_allergen_keys=active_allergens,
        custom_keywords=custom_keywords,
        enable_fuzzy=True,
    ) if ing else None
    highlighted_html = (
        AllergenMatcher.render_highlighted_html(
            extracted_text=analysis["zones"]["cleaned_text"],
            flagged_words=analysis["flagged_words"],
            precautionary_words=analysis["precautionary_words"],
        )
        if analysis
        else ""
    )
    scan_id = None
    if prod.get("status") == "success":
        scan_id = _log_barcode_scan(
            source_type="Barcode Image",
            code=code,
            prod=prod,
            analysis=analysis,
            active_allergens=active_allergens,
            custom_keywords=custom_keywords,
            profile_name=profile_name,
            annotated_img=annotated if annotated is not None else bgr,
        )
    return JSONResponse({
        "scan_id": scan_id,
        "decoded": code,
        "annotated_image": _encode_img_b64(preview_img),
        "image_width": int(image_width),
        "image_height": int(image_height),
        "product": prod,
        "analysis": analysis,
        "highlighted_html": highlighted_html,
    })


async def lookup_barcode(request: Request) -> JSONResponse:
    code = request.path_params["code"]
    allergens_param = request.query_params.get("allergens", "")
    custom_param = request.query_params.get("custom_keywords", "[]")
    profile_name = request.query_params.get("profile_name", "").strip()
    active_allergens = [a for a in allergens_param.split(",") if a] or ["milk", "peanuts", "tree_nuts", "eggs", "soy"]
    try:
        custom_keywords: List[str] = json.loads(custom_param)
    except Exception:
        custom_keywords = []

    prod = await asyncio.to_thread(BarcodeService.lookup_product, code, allow_network=True)
    if prod.get("status") != "success":
        return JSONResponse(prod, status_code=404)

    ing = prod.get("ingredients_text") or ""
    analysis = matcher.analyze(
        extracted_text=ing,
        active_allergen_keys=active_allergens,
        custom_keywords=custom_keywords,
        enable_fuzzy=True,
    ) if ing else None
    highlighted_html = (
        AllergenMatcher.render_highlighted_html(
            extracted_text=analysis["zones"]["cleaned_text"],
            flagged_words=analysis["flagged_words"],
            precautionary_words=analysis["precautionary_words"],
        )
        if analysis
        else ""
    )
    scan_id = _log_barcode_scan(
        source_type="Barcode Lookup",
        code=code,
        prod=prod,
        analysis=analysis,
        active_allergens=active_allergens,
        custom_keywords=custom_keywords,
        profile_name=profile_name,
    )
    return JSONResponse({"scan_id": scan_id, "product": prod, "analysis": analysis, "highlighted_html": highlighted_html})


async def run_benchmark(request: Request) -> JSONResponse:
    global _benchmark_cache
    refresh = request.query_params.get("refresh", "").lower() == "true"
    if _benchmark_cache is None or refresh:
        _benchmark_cache = await asyncio.to_thread(
            ProjectEvaluator.run_benchmark,
            matcher=matcher,
            ocr_engine=ocr_engine,
            ml_clf=ml_classifier,
        )
    return JSONResponse(_benchmark_cache)


async def search_taxonomy(request: Request) -> JSONResponse:
    q = request.query_params.get("q", "")
    hits = db.search_synonyms(q)
    return JSONResponse({"results": hits, "counts": db.get_synonym_counts()})


async def add_taxonomy_synonym(request: Request) -> JSONResponse:
    payload = await request.json()
    cat_key = str(payload.get("category_key", "")).strip()
    syn = str(payload.get("synonym", "")).strip()
    if not db.add_custom_synonym(cat_key, syn):
        return JSONResponse({"error": "Invalid category or synonym."}, status_code=400)
    matcher.reload_taxonomy(db.get_taxonomy())
    return JSONResponse({"added": True, "counts": db.get_synonym_counts()})


async def get_history(request: Request) -> JSONResponse:
    limit = min(500, max(1, int(request.query_params.get("limit", "200"))))
    return JSONResponse({"history": db.get_scan_history_detailed(limit=limit, include_images=False)})


async def get_history_record(request: Request) -> JSONResponse:
    scan_id = int(request.path_params["scan_id"])
    record = db.get_scan_record(scan_id)
    if not record:
        return JSONResponse({"error": "Scan record not found."}, status_code=404)
    return JSONResponse({"record": record})


async def delete_history_record(request: Request) -> JSONResponse:
    scan_id = int(request.path_params["scan_id"])
    deleted = db.delete_scan_record(scan_id)
    if not deleted:
        return JSONResponse({"error": "Scan record not found."}, status_code=404)
    return JSONResponse({"deleted": True, "id": scan_id})


async def export_history(request: Request) -> Response:
    fmt = request.query_params.get("format", "json").lower()
    if fmt == "csv":
        import csv
        rows = db.get_scan_history(limit=500)
        buf = io.StringIO()
        if rows:
            writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        return Response(
            content=buf.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="safeeats_scan_history.csv"'},
        )
    detailed = db.get_scan_history_detailed(limit=500, include_images=False)
    return Response(
        content=json.dumps({"exported_at": datetime.now().isoformat(timespec="seconds"), "count": len(detailed), "history": detailed}, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="safeeats_scan_history.json"'},
    )


async def clear_history(request: Request) -> JSONResponse:
    db.clear_scan_history()
    return JSONResponse({"cleared": True})


async def generate_pdf_report(request: Request) -> Response:
    payload = await request.json()
    evidence_pil = None
    ev_b64 = payload.get("evidence_image", "")
    if ev_b64 and "," in ev_b64:
        try:
            raw = base64.b64decode(ev_b64.split(",", 1)[1])
            evidence_pil = Image.open(io.BytesIO(raw))
        except Exception:
            evidence_pil = None

    pdf_bytes = await asyncio.to_thread(
        ReportGenerator.generate_pdf,
        analysis_result=payload.get("analysis_result", {}),
        ocr_stats=payload.get("ocr_stats"),
        quality_stats=payload.get("quality_stats"),
        date_stats=payload.get("date_stats"),
        product_label_name=payload.get("product_name", "Packaged Food Scan"),
        engine_type="OpenCV + Multi-Pass Tesseract + Semantic Rule Engine",
        evidence_pil_image=evidence_pil,
    )
    return StreamingResponse(
        io.BytesIO(pdf_bytes),
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="verilabel_allergen_audit.pdf"'}
    )


routes: List[Any] = [
    Route("/api/health", health, methods=["GET"]),
    Route("/api/allergens", get_allergens, methods=["GET"]),
    Route("/api/profiles", save_profile, methods=["POST"]),
    Route("/api/samples", get_samples, methods=["GET"]),
    Route("/api/sample-image/{filename}", get_sample_image, methods=["GET"]),
    Route("/api/scan", scan_label, methods=["POST"]),
    Route("/api/reverify", reverify_text, methods=["POST"]),
    Route("/api/barcode-decode", decode_barcode_image, methods=["POST"]),
    Route("/api/barcode-image", decode_barcode_image, methods=["POST"]),
    Route("/api/barcode/{code}", lookup_barcode, methods=["GET"]),
    Route("/api/benchmark", run_benchmark, methods=["GET"]),
    Route("/api/taxonomy/search", search_taxonomy, methods=["GET"]),
    Route("/api/taxonomy/synonym", add_taxonomy_synonym, methods=["POST"]),
    Route("/api/history", get_history, methods=["GET"]),
    Route("/api/history", clear_history, methods=["DELETE"]),
    Route("/api/history/export", export_history, methods=["GET"]),
    Route("/api/history/{scan_id:int}", get_history_record, methods=["GET"]),
    Route("/api/history/{scan_id:int}", delete_history_record, methods=["DELETE"]),
    Route("/api/report-pdf", generate_pdf_report, methods=["POST"]),
]

if FRONTEND_DIST.exists():
    routes.append(Mount("/", app=StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend"))

app = Starlette(routes=routes)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
