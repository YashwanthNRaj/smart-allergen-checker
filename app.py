"""
Smart Product Label and Allergen Checker
Local Computer Vision, Multi-Pass OCR, Semantic Rule Matching & Uncertainty Verification
Department of Artificial Intelligence & Machine Learning
Seshadripuram Institute of Technology, Mysuru | VTU Miniproject (BCS586)
"""

import io
import sys
from pathlib import Path
from typing import Dict, Any, List

PROJECT_ROOT = Path(__file__).parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.database import AllergenDatabase
from src.preprocessor import LabelPreprocessor
from src.ocr_engine import OCREngine
from src.allergen_matcher import AllergenMatcher
from src.ml_classifier import ClassicalAllergenMLClassifier
from src.barcode_service import BarcodeService
from src.expiry_detector import ExpiryDetector
from src.report_generator import ReportGenerator
from src.evaluator import ProjectEvaluator

# ----------------- PAGE CONFIGURATION -----------------
st.set_page_config(
    page_title="Smart Product Label & Allergen Checker | BCS586",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------- CLINICAL-GRADE STYLING -----------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #1d3557 100%);
        padding: 22px 28px;
        border-radius: 14px;
        color: #f8fafc;
        margin-bottom: 18px;
        box-shadow: 0 10px 25px -8px rgba(15, 23, 42, 0.35);
        border: 1px solid rgba(148, 163, 184, 0.25);
    }

    .hero-kicker {
        color: #93c5fd;
        font-size: 0.78rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        font-weight: 700;
        margin-bottom: 4px;
    }

    .hero-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 12px;
    }

    .hero-pill {
        background: rgba(59, 130, 246, 0.16);
        border: 1px solid rgba(147, 197, 253, 0.35);
        color: #dbeafe;
        padding: 4px 11px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }

    .safety-banner {
        background: #f8fafc;
        border: 1px solid #cbd5e1;
        border-left: 4px solid #2563eb;
        border-radius: 8px;
        padding: 10px 14px;
        font-size: 0.86rem;
        color: #334155;
        margin-bottom: 16px;
    }

    .verdict-box {
        padding: 18px 22px;
        border-radius: 12px;
        margin: 14px 0;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
    }

    .verdict-danger {
        background: #fef2f2;
        border: 2px solid #dc2626;
        color: #7f1d1d;
    }

    .verdict-warning {
        background: #fffbeb;
        border: 2px solid #d97706;
        color: #78350f;
    }

    .verdict-success {
        background: #ecfdf5;
        border: 2px solid #059669;
        color: #064e3b;
    }

    .evidence-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 5px solid #dc2626;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 10px;
    }

    .highlight-box {
        background: #ffffff;
        border: 1px solid #cbd5e1;
        border-radius: 10px;
        padding: 14px 16px;
        line-height: 1.75;
        font-size: 0.94rem;
        color: #0f172a;
    }

    .badge-tag {
        display: inline-block;
        padding: 3px 9px;
        border-radius: 6px;
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }

    .badge-red { background: #fee2e2; color: #b91c1c; }
    .badge-amber { background: #fef3c7; color: #b45309; }
    .badge-blue { background: #dbeafe; color: #1d4ed8; }
    .badge-green { background: #d1fae5; color: #047857; }
</style>
""", unsafe_allow_html=True)


# ----------------- CACHED RESOURCES -----------------
@st.cache_resource
def get_database() -> AllergenDatabase:
    return AllergenDatabase()

@st.cache_resource
def get_ocr_engine() -> OCREngine:
    return OCREngine()

@st.cache_resource
def get_ml_classifier() -> ClassicalAllergenMLClassifier:
    return ClassicalAllergenMLClassifier()

@st.cache_data(ttl=600, show_spinner=False)
def cached_barcode_lookup(barcode: str) -> Dict[str, Any]:
    return BarcodeService.lookup_product(barcode, allow_network=True)


db = get_database()
ocr_engine = get_ocr_engine()
ml_classifier = get_ml_classifier()
matcher = AllergenMatcher(taxonomy_data=db.get_taxonomy())
available_allergens = matcher.get_available_allergens()
synonym_counts = db.get_synonym_counts()

# ----------------- SIDEBAR CONFIGURATION -----------------
with st.sidebar:
    st.markdown("### 👤 User Allergy Profile")
    saved_profiles = db.list_profiles()
    profile_names = list(saved_profiles.keys()) + ["Custom Selection"]
    default_idx = 0 if "Big 5 Common (Milk, Peanut, Tree Nut, Egg, Soy)" in profile_names else 0

    selected_profile = st.selectbox(
        "Saved Profile Preset (SQLite)",
        profile_names,
        index=default_idx,
        key="profile_preset_selector"
    )

    profile_data = saved_profiles.get(selected_profile, {"allergens": ["milk", "peanuts", "tree_nuts", "eggs", "soy"], "custom_keywords": []})
    default_allergens = set(profile_data.get("allergens", []))
    default_custom = ", ".join(profile_data.get("custom_keywords", []))

    st.markdown("#### Monitored Allergens")
    selected_allergens: List[str] = []
    cols = st.columns(2)
    for i, (key, name) in enumerate(available_allergens.items()):
        col = cols[i % 2]
        short_label = name.split(" & ")[0].replace("Crustacean Shellfish", "Crustaceans")
        cnt = synonym_counts.get(key, 0)
        checked = col.checkbox(
            short_label,
            value=(key in default_allergens),
            key=f"chk_{selected_profile}_{key}",
            help=f"{name} ({cnt} tracked synonyms)"
        )
        if checked:
            selected_allergens.append(key)

    custom_input = st.text_input(
        "Custom Ingredient Keywords",
        value=default_custom,
        placeholder="e.g. gelatin, aspartame, msg, red 40",
        key=f"custom_kw_{selected_profile}"
    )
    custom_keywords = [w.strip() for w in custom_input.split(",") if w.strip()]

    with st.expander("💾 Save Current Profile to SQLite"):
        new_prof_name = st.text_input("Profile Name", placeholder="e.g. Family Safe List")
        if st.button("Save Profile", width="stretch"):
            if db.save_profile(new_prof_name, selected_allergens, custom_keywords):
                st.success(f"Saved '{new_prof_name}'!")
                st.rerun()
            else:
                st.warning("Enter a valid profile name.")

    st.markdown("---")
    st.markdown("### ⚙️ Verification Engine")
    engine_mode = st.radio(
        "Matching Mode",
        [
            "Multi-Pass CV + Rule + Fuzzy + ML Cross-Check",
            "Strict Exact Synonym Rule-Only"
        ],
        index=0
    )
    use_fuzzy = "Fuzzy" in engine_mode
    fuzzy_threshold = st.slider("Fuzzy OCR Tolerance (%)", 80, 95, 84, disabled=not use_fuzzy)
    show_ml_crosscheck = st.checkbox("Show Classical TF-IDF ML Scores", value=True)
    enable_expiry = st.checkbox("Inspect Expiry / MFD Dates", value=True)
    show_all_ocr_boxes = st.checkbox("Show All Verified Token Boxes", value=False)

    st.markdown("---")
    st.caption(
        "**SIT Mysuru | Dept. of AI & ML**\n\n"
        "Miniproject BCS586 (2026–2027)\n\n"
        "100% Local & Open-Source Execution"
    )

# ----------------- HERO HEADER & SAFETY DISCLAIMER -----------------
st.markdown(f"""
<div class="hero-banner">
    <div class="hero-kicker">Seshadripuram Institute of Technology, Mysuru • Dept. of AI &amp; Machine Learning • BCS586</div>
    <h1 style="margin:0; font-size:1.75rem; font-weight:800; letter-spacing:-0.02em;">
        🛡️ Smart Product Label &amp; Allergen Checker
    </h1>
    <p style="margin:6px 0 0 0; color:#cbd5e1; font-size:0.93rem;">
        OpenCV preprocessing, multi-pass Tesseract OCR, semantic ingredient segmentation, synonym &amp; fuzzy matching, visual evidence highlighting, and calibrated uncertainty flagging.
    </p>
    <div class="hero-pills">
        <span class="hero-pill">Active Allergens: {len(selected_allergens)} Selected</span>
        <span class="hero-pill">Tracked Lexicon: {sum(synonym_counts.values())} Terms (SQLite)</span>
        <span class="hero-pill">Engine: {'Rule + Fuzzy + ML Check' if use_fuzzy else 'Strict Rule-Only'}</span>
        <span class="hero-pill">Offline Local Execution</span>
    </div>
</div>
<div class="safety-banner">
    <b>Safety &amp; Scope Notice:</b> This tool supports careful food label reading by showing matched ingredient text and flagging uncertain OCR for manual inspection. It does <b>not</b> provide medical advice and does <b>not</b> guarantee that a product is safe. Always verify physical packaging directly.
</div>
""", unsafe_allow_html=True)

# ----------------- APPLICATION TABS -----------------
tab_scan, tab_barcode, tab_pipeline, tab_eval, tab_db, tab_viva = st.tabs([
    "🔍 Label Scanner & Evidence",
    "🏷️ Barcode Lookup (Optional)",
    "🧪 CV Preprocessing Inspector",
    "📊 Evaluation & Ablations",
    "📚 Allergen DB & History",
    "🎓 BCS586 Architecture & Viva"
])


def _render_verdict_banner(verdict: str, summary_text: str, active_count: int) -> None:
    if verdict == "POTENTIAL_ALLERGEN_DETECTED":
        st.markdown(f"""
        <div class="verdict-box verdict-danger">
            <h3 style="margin:0 0 6px 0; color:#b91c1c;">🚨 Potential Allergen Detected</h3>
            <div style="font-size:1.0rem; font-weight:600;">{summary_text}</div>
            <div style="font-size:0.84rem; margin-top:6px;">
                Review the highlighted ingredient evidence below and verify the physical packaging directly.
            </div>
        </div>
        """, unsafe_allow_html=True)
    elif verdict == "UNABLE_TO_VERIFY":
        st.markdown(f"""
        <div class="verdict-box verdict-warning">
            <h3 style="margin:0 0 6px 0; color:#b45309;">⚠️ Unable to Verify (Manual Check Required)</h3>
            <div style="font-size:1.0rem; font-weight:600;">{summary_text}</div>
            <div style="font-size:0.84rem; margin-top:6px;">
                Image quality or OCR confidence is below the safety verification threshold. Retake a sharper photo, inspect the package directly, or manually edit the extracted text below.
            </div>
        </div>
        """, unsafe_allow_html=True)
    elif verdict == "CROSS_CONTAMINATION_RISK":
        st.markdown(f"""
        <div class="verdict-box verdict-warning">
            <h3 style="margin:0 0 6px 0; color:#b45309;">⚠️ Precautionary Cross-Contamination Advisory Present</h3>
            <div style="font-size:1.0rem; font-weight:600;">{summary_text}</div>
            <div style="font-size:0.84rem; margin-top:6px;">
                No direct ingredient match was found, but a manufacturer facility/trace advisory appears on the label.
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="verdict-box verdict-success">
            <h3 style="margin:0 0 6px 0; color:#047857;">✅ No Match in Extracted Text</h3>
            <div style="font-size:1.0rem; font-weight:600;">{summary_text}</div>
            <div style="font-size:0.84rem; margin-top:6px;">
                Checked against {active_count} selected allergen category(ies). This does not guarantee product safety — always confirm the physical label.
            </div>
        </div>
        """, unsafe_allow_html=True)


# =========================================================================
# TAB 1: LABEL SCANNER & EVIDENCE
# =========================================================================
with tab_scan:
    st.markdown("### 📷 Capture or Upload Packaging Label")

    input_mode = st.radio(
        "Input Source",
        ["📑 Preset Sample Labels (12 Cases)", "📤 Upload Label Image", "📸 Live Camera Snapshot"],
        horizontal=True
    )

    input_pil_img = None
    label_caption = "Food Label"
    source_type = "Preset Sample"

    if input_mode == "📑 Preset Sample Labels (12 Cases)":
        samples_dir = PROJECT_ROOT / "data" / "sample_labels"
        sample_options = {
            "01. Choco-Chip Cookies (Wheat, Whey, Caseinate, Soy + May Contain)": "1_choco_biscuit_dairy_soy.png",
            "02. Pro-Crunch Protein Bar (Peanuts, Almond Butter Trap + Facility Warning)": "2_peanut_almond_bar.png",
            "03. Nature Pure Dried Mango (Allergen-Free Snack)": "3_safe_organic_mango.png",
            "04. Blurry & Noisy Label (Tests 'Unable to Verify' Safety Gate)": "4_degraded_blurry_label.png",
            "05. Multigrain Artisan Bread (Wheat, Barley Malt, Sesame + EXPIRED)": "5_expired_artisan_bread.png",
            "06. Noir 85% Dark Chocolate (Dark Wrapper + Cocoa Butter Trap)": "6_dark_chocolate_cocoa_butter.png",
            "07. Oat & Coconut Blend (Tilted -9.5° + Oat/Coconut Milk & Gluten-Free Trap)": "7_skewed_oat_milk_gluten_free.png",
            "08. Mysuru Royal Kaju Mixture (Indian Synonyms: Maida, Ghee, Kaju, INS 220)": "8_indian_namkeen_regional.png",
            "09. Deli Mayo & Tahini Dip (Uneven Shadow + Ovalbumin, Tahini, Mustard)": "9_uneven_shadow_egg_mustard.png",
            "10. Partial Torn Package (Cropped Label -> 'Unable to Verify')": "10_cropped_partial_label.png",
            "11. Velvet Protein Shake (Low Contrast + -14° Tilt + Casein/Whey)": "11_low_contrast_tilted_casein.png",
            "12. Bangkok Tom Yum Soup Base (Compact Print + Crustaceans, Fish, Soy)": "12_seafood_broth_fuzzy_ocr.png"
        }
        chosen_sample = st.selectbox("Select a test packaging label:", list(sample_options.keys()))
        chosen_path = samples_dir / sample_options[chosen_sample]
        if chosen_path.exists():
            input_pil_img = Image.open(chosen_path)
            label_caption = chosen_sample.split(". ", 1)[1]
            source_type = "Preset Sample"

    elif input_mode == "📤 Upload Label Image":
        uploaded = st.file_uploader("Upload food ingredient label photo", type=["png", "jpg", "jpeg", "webp"])
        if uploaded is not None:
            input_pil_img = Image.open(uploaded)
            label_caption = uploaded.name
            source_type = "Image Upload"

    else:
        cam_photo = st.camera_input("Align the ingredient list inside the frame and capture")
        if cam_photo is not None:
            input_pil_img = Image.open(cam_photo)
            label_caption = "Live Camera Capture"
            source_type = "Webcam Capture"

    if input_pil_img is not None:
        raw_cv = LabelPreprocessor.pil_to_cv(input_pil_img)

        with st.spinner("Running OpenCV preprocessing, multi-pass OCR, and semantic allergen verification..."):
            canonical_bgr, candidates, quality_stats = LabelPreprocessor.prepare_ocr_bundle(raw_cv)
            ocr_res = ocr_engine.extract_best(candidates, quality_stats)
            raw_gray_ocr = ocr_engine.extract_data(candidates["raw_gray"])

            ocr_uncertain = ocr_res["is_uncertain"] or (not quality_stats["is_viable"])
            uncertain_reasons = list(dict.fromkeys(ocr_res["uncertain_reasons"] + quality_stats["issues"]))

            analysis_result = matcher.analyze(
                extracted_text=ocr_res["full_text"],
                active_allergen_keys=selected_allergens,
                custom_keywords=custom_keywords,
                enable_fuzzy=use_fuzzy,
                fuzzy_threshold=float(fuzzy_threshold),
                ocr_uncertain=ocr_uncertain,
                uncertain_reasons=uncertain_reasons
            )

            date_res = ExpiryDetector.detect_dates(ocr_res["full_text"]) if enable_expiry else {
                "status": "SKIPPED", "status_message": "Disabled", "expiry_date": None,
                "mfd_date": None, "date_highlight_tokens": []
            }

            evidence_bgr = ocr_engine.draw_evidence_boxes(
                canonical_bgr=canonical_bgr,
                tokens=ocr_res["tokens"],
                flagged_words=analysis_result["flagged_words"],
                precautionary_words=analysis_result["precautionary_words"],
                expiry_words=date_res.get("date_highlight_tokens", []),
                show_all_verified=show_all_ocr_boxes
            )
            evidence_pil = LabelPreprocessor.cv_to_pil(evidence_bgr)

        # Share active scan with Tab 3 (CV Preprocessing Inspector)
        st.session_state["active_cv_bgr"] = raw_cv
        st.session_state["active_cv_name"] = label_caption
        st.session_state["active_ocr_stats"] = ocr_res
        st.session_state["active_raw_ocr_stats"] = raw_gray_ocr
        st.session_state["active_quality"] = quality_stats

        # Persist scan once per unique scan signature
        scan_sig = f"{label_caption}|{analysis_result['verdict']}|{','.join(sorted(selected_allergens))}|{use_fuzzy}|{fuzzy_threshold}"
        if st.session_state.get("last_logged_sig") != scan_sig:
            db.log_scan(
                source_type=source_type,
                product_name=label_caption,
                engine_mode="Rule+Fuzzy" if use_fuzzy else "Exact-Rule",
                verdict=analysis_result["verdict"],
                matched_categories=[m["category_name"] for m in analysis_result["matches"]],
                matched_terms=[m["matched_term"] for m in analysis_result["matches"]],
                precautionary_count=len(analysis_result["precautionary"]),
                ocr_avg_conf=ocr_res["avg_confidence"],
                quality_score=quality_stats["score"],
                expiry_date=date_res.get("expiry_date"),
                expiry_status=date_res.get("status")
            )
            st.session_state["last_logged_sig"] = scan_sig

        # Visual Side-by-Side Comparison
        col_left, col_right = st.columns(2)
        with col_left:
            st.image(input_pil_img, caption=f"Input Photo: {label_caption}", width="stretch")
            q_color = "badge-green" if quality_stats["is_viable"] else "badge-amber"
            st.markdown(
                f"<span class='badge-tag {q_color}'>Quality: {quality_stats['score']}/100 ({quality_stats['status']})</span> "
                f"<span class='badge-tag badge-blue'>Sharpness: {quality_stats['laplacian_variance']}</span> "
                f"<span class='badge-tag badge-blue'>Contrast Span: {quality_stats['dynamic_span']}</span>",
                unsafe_allow_html=True
            )

        with col_right:
            st.image(
                evidence_pil,
                caption=f"Visual Evidence Overlay — Pass: {ocr_res.get('selected_variant', 'primary')}",
                width="stretch"
            )
            st.markdown(
                "<span class='badge-tag badge-red'>Red: Matched Allergen</span> "
                "<span class='badge-tag badge-amber'>Amber: Uncertain / Advisory</span> "
                "<span class='badge-tag badge-blue'>Blue: Date Code</span>",
                unsafe_allow_html=True
            )

        # Verdict Banner
        _render_verdict_banner(analysis_result["verdict"], analysis_result["summary"], len(selected_allergens))

        if analysis_result.get("contradictions"):
            for c in analysis_result["contradictions"]:
                st.error(f"⚠️ **Label Claim Contradiction:** {c}")

        # KPI Row
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Matched Rules", f"{len(analysis_result['matches'])} Hit(s)")
        m2.metric(
            "OCR Mean Confidence",
            f"{ocr_res['avg_confidence']}%",
            delta=f"{ocr_res['low_conf_count']} uncertain token(s)"
        )
        m3.metric("Precautionary Notices", f"{len(analysis_result['precautionary'])}")
        m4.metric(
            "Expiry Date",
            date_res.get("expiry_date") or "Not Visible",
            delta=date_res.get("status") if date_res.get("expiry_date") else "N/A"
        )

        st.markdown("---")
        c_ev, c_side = st.columns([1.3, 0.7])

        with c_ev:
            st.markdown("#### 🔬 Inline Highlighted Extracted Evidence")
            low_conf_tokens = ocr_res.get("low_conf_words", [])
            highlighted_html = AllergenMatcher.render_highlighted_html(
                extracted_text=analysis_result["zones"]["cleaned_text"],
                flagged_words=analysis_result["flagged_words"],
                precautionary_words=analysis_result["precautionary_words"],
                low_conf_words=low_conf_tokens
            )
            st.markdown(f'<div class="highlight-box">{highlighted_html}</div>', unsafe_allow_html=True)

            with st.expander("🧩 Semantic Zone Segmentation (Step 4 Architecture)"):
                zones = analysis_result["zones"]
                z_df = pd.DataFrame([
                    {"Semantic Zone": "Ingredients List", "Extracted Content": zones["ingredients_text"] or "—"},
                    {"Semantic Zone": "Contains / Allergy Advice", "Extracted Content": zones["contains_text"] or "—"},
                    {"Semantic Zone": "Precautionary / Facility", "Extracted Content": zones["precautionary_text"] or "—"},
                    {"Semantic Zone": "Free-From Claims", "Extracted Content": zones["free_from_text"] or "—"},
                ])
                st.table(z_df)

            st.markdown("#### 🚨 Matched Allergen Details")
            if analysis_result["matches"]:
                for m in analysis_result["matches"]:
                    st.markdown(f"""
                    <div class="evidence-card">
                        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                            <span style="font-weight:700; font-size:1.02rem; color:#991b1b;">
                                {m['category_name']}
                            </span>
                            <span class="badge-tag badge-red">{m['match_type']} • {m['severity']}</span>
                        </div>
                        <div style="font-size:0.9rem; margin-bottom:6px;">
                            <b>Matched Text:</b> <code>{m['matched_term']}</code>
                            (Canonical: <code>{m['canonical_synonym']}</code>)
                        </div>
                        <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:6px; padding:8px 12px; font-size:0.86rem; font-style:italic;">
                            "{m['evidence_context']}"
                        </div>
                        <div style="font-size:0.8rem; color:#475569; margin-top:6px;">
                            ℹ️ {m['clinical_note']}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.info("No direct allergen synonyms matched for the currently selected allergy profile.")

            if analysis_result["precautionary"]:
                st.markdown("#### 🏭 Precautionary / Cross-Contamination Warnings")
                for p in analysis_result["precautionary"]:
                    st.warning(f"**\"{p['phrase']}\"** — {p['note']}")

            if analysis_result.get("uncertainty_reasons"):
                st.markdown("#### ⚠️ Uncertainty / Manual Check Diagnostics")
                for r in analysis_result["uncertainty_reasons"]:
                    st.warning(f"• {r}")

            # Human-in-the-loop Manual Verification Editor
            with st.expander(
                "✏️ Manual OCR Check & Text Re-Verification",
                expanded=(analysis_result["verdict"] == "UNABLE_TO_VERIFY")
            ):
                st.caption("If OCR misread blurry or curved text, edit the text below and re-run the rule engine directly.")
                manual_text = st.text_area(
                    "Corrected Label Text",
                    value=ocr_res["full_text"],
                    height=110,
                    key=f"manual_edit_{label_caption}"
                )
                if st.button("Re-Verify Corrected Text", type="primary"):
                    manual_res = matcher.analyze(
                        extracted_text=manual_text,
                        active_allergen_keys=selected_allergens,
                        custom_keywords=custom_keywords,
                        enable_fuzzy=use_fuzzy,
                        fuzzy_threshold=float(fuzzy_threshold),
                        ocr_uncertain=False
                    )
                    _render_verdict_banner(manual_res["verdict"], manual_res["summary"], len(selected_allergens))
                    if manual_res["matches"]:
                        for mm in manual_res["matches"]:
                            st.error(f"**{mm['category_name']}**: matched `{mm['matched_term']}` ({mm['match_type']})")

        with c_side:
            st.markdown("#### 📅 Shelf-Life Inspection")
            if enable_expiry:
                if date_res["status"] == "EXPIRED":
                    st.error(f"⛔ {date_res['status_message']}")
                elif date_res["status"] == "EXPIRING_SOON":
                    st.warning(f"⏳ {date_res['status_message']}")
                elif date_res["status"] == "SAFE_SHELF_LIFE":
                    st.success(f"📆 {date_res['status_message']}")
                else:
                    st.info("No date code detected in extracted text.")
                if date_res.get("mfd_date"):
                    st.caption(f"Manufacturing / Packed Date: **{date_res['mfd_date']}**")

            if show_ml_crosscheck and ocr_res["full_text"].strip():
                st.markdown("#### 🤖 Classical ML Cross-Check")
                st.caption("TF-IDF + Logistic Regression secondary risk check (Kına 2025 baseline; non-authoritative).")
                ml_probs = ml_classifier.predict_probabilities(
                    analysis_result["zones"].get("ingredients_text") or ocr_res["full_text"],
                    selected_allergens
                )
                if ml_probs:
                    top_probs = sorted(ml_probs.items(), key=lambda x: x[1], reverse=True)[:5]
                    for ck, prob in top_probs:
                        disp_name = available_allergens.get(ck, ck)
                        st.progress(min(1.0, prob), text=f"{disp_name}: {prob * 100:.0f}%")

            st.markdown("#### 📥 Audit Report Export")
            pdf_bytes = ReportGenerator.generate_pdf(
                analysis_result=analysis_result,
                ocr_stats=ocr_res,
                quality_stats=quality_stats,
                date_stats=date_res,
                product_label_name=label_caption,
                engine_type="OpenCV + Multi-Pass Tesseract + Semantic Rule Engine",
                evidence_pil_image=evidence_pil
            )
            st.download_button(
                label="📄 Download Diagnostic PDF Report",
                data=pdf_bytes,
                file_name=f"allergen_audit_{label_caption.replace(' ', '_')[:35]}.pdf",
                mime="application/pdf",
                width="stretch"
            )
    else:
        st.info("Select a sample label, upload a photo, or capture with your camera to run verification.")


# =========================================================================
# TAB 2: BARCODE & OPEN FOOD FACTS (OPTIONAL MODULE)
# =========================================================================
with tab_barcode:
    st.markdown("### 🏷️ Optional Barcode Scanner & Open Food Facts Lookup")
    st.caption("Upload a barcode image, test a generated EAN-13 sample, or enter a product barcode manually.")

    b_col1, b_col2 = st.columns(2)
    decoded_from_img = None

    with b_col2:
        st.markdown("#### Decode Barcode from Image")
        bc_mode = st.radio("Barcode Image Source", ["Sample EAN-13 Barcodes", "Upload Barcode Image"], horizontal=True)
        bc_cv_img = None
        if bc_mode == "Sample EAN-13 Barcodes":
            bc_dir = PROJECT_ROOT / "data" / "sample_barcodes"
            bc_samples = {
                "Nutella Hazelnut Spread (3017620422003)": "nutella_3017620422003.png",
                "Snickers Chocolate Bar (5000159461122)": "snickers_5000159461122.png",
                "Britannia Good Day Cashew (8901063019126)": "britannia_goodday_8901063019126.png"
            }
            chosen_bc = st.selectbox("Choose Sample Barcode Image", list(bc_samples.keys()))
            bc_path = bc_dir / bc_samples[chosen_bc]
            if bc_path.exists():
                bc_cv_img = cv2.imread(str(bc_path))
        else:
            bc_file = st.file_uploader("Upload barcode photo", type=["png", "jpg", "jpeg"], key="bc_up")
            if bc_file is not None:
                bc_cv_img = LabelPreprocessor.pil_to_cv(Image.open(bc_file))

        if bc_cv_img is not None:
            decoded_from_img, annotated_bc = BarcodeService.detect_barcode_from_image(bc_cv_img)
            if decoded_from_img:
                st.success(f"Decoded EAN-13 Barcode: **`{decoded_from_img}`**")
                st.image(LabelPreprocessor.cv_to_pil(annotated_bc), caption="Detected Barcode Region", width=320)
            else:
                st.image(LabelPreprocessor.cv_to_pil(bc_cv_img), width=280)
                st.warning("Could not decode barcode from image. You can enter digits manually on the left.")

    with b_col1:
        st.markdown("#### Product Catalog Query")
        demo_barcodes = {
            "3017620422003 — Nutella Hazelnut Spread": "3017620422003",
            "7622210449283 — Oreo Original Biscuits": "7622210449283",
            "5000159461122 — Snickers Chocolate Bar": "5000159461122",
            "8901262010047 — Amul Pasteurised Butter": "8901262010047",
            "5000157024671 — Kellogg's Corn Flakes": "5000157024671",
            "8901063019126 — Britannia Good Day Cashew": "8901063019126"
        }
        preset_bc = st.selectbox("Demo Catalog Presets", list(demo_barcodes.keys()))
        default_bc_val = decoded_from_img or demo_barcodes[preset_bc]
        input_barcode = st.text_input("Barcode / EAN-13", value=default_bc_val)
        lookup_clicked = st.button("🔎 Lookup Product & Check Allergens", type="primary")

    if lookup_clicked or decoded_from_img:
        st.markdown("---")
        with st.spinner(f"Querying catalog for {input_barcode}..."):
            prod_info = cached_barcode_lookup(input_barcode)

        if prod_info.get("status") == "success":
            pc1, pc2 = st.columns([1.3, 0.7])
            with pc1:
                st.markdown(f"### {prod_info['product_name']}")
                st.caption(f"Brand: **{prod_info.get('brands', 'N/A')}** | Source: **{prod_info.get('source')}** | Nutri-Score: **`{prod_info.get('nutriscore_grade', 'N/A')}`**")
                ing_txt = prod_info.get("ingredients_text") or ""
                st.markdown("**Ingredients:**")
                st.write(ing_txt or "Ingredient list not provided in database record.")
                if ing_txt:
                    bc_res = matcher.analyze(
                        extracted_text=ing_txt,
                        active_allergen_keys=selected_allergens,
                        custom_keywords=custom_keywords,
                        enable_fuzzy=use_fuzzy
                    )
                    _render_verdict_banner(bc_res["verdict"], bc_res["summary"], len(selected_allergens))
                    for m in bc_res["matches"]:
                        st.error(f"🚨 **{m['category_name']}**: matched `{m['matched_term']}` ({m['match_type']})")
            with pc2:
                if prod_info.get("image_url"):
                    st.image(prod_info["image_url"], width=220)
                st.markdown("**Catalog Declared Tags:**")
                for tag in prod_info.get("allergens_tags", []):
                    st.markdown(f"- ⚠️ {tag}")
        else:
            st.error(prod_info.get("message", "Product not found."))


# =========================================================================
# TAB 3: CV PREPROCESSING INSPECTOR
# =========================================================================
with tab_pipeline:
    st.markdown("### 🧪 OpenCV Digital Image Processing Inspector")
    st.caption("Inspects the active label from Tab 1 (or any selected test label) across all 8 preprocessing stages and OCR token confidence metrics.")

    active_bgr = st.session_state.get("active_cv_bgr")
    active_name = st.session_state.get("active_cv_name", "Sample Label")

    if active_bgr is None:
        fallback_path = PROJECT_ROOT / "data" / "sample_labels" / "7_skewed_oat_milk_gluten_free.png"
        if fallback_path.exists():
            active_bgr = cv2.imread(str(fallback_path))
            active_name = "Tilted Oat & Coconut Blend (Default Preview)"

    if active_bgr is not None:
        st.info(f"**Currently Inspecting:** `{active_name}`")
        stages = LabelPreprocessor.get_pipeline_stages(active_bgr)
        stage_items = list(stages.items())

        for row_start in range(0, len(stage_items), 4):
            cols_s = st.columns(4)
            for col, (title, mat) in zip(cols_s, stage_items[row_start:row_start + 4]):
                with col:
                    st.markdown(f"**{title}**")
                    st.image(LabelPreprocessor.cv_to_pil(mat), width="stretch")

        st.markdown("---")
        ocr_stats = st.session_state.get("active_ocr_stats")
        raw_stats = st.session_state.get("active_raw_ocr_stats")
        if ocr_stats and raw_stats:
            c_cmp1, c_cmp2 = st.columns([1.0, 1.0])
            with c_cmp1:
                st.markdown("#### Raw Grayscale vs Preprocessed Multi-Pass OCR")
                cmp_df = pd.DataFrame([
                    {
                        "Metric": "Extracted Words",
                        "Raw Grayscale": str(raw_stats["total_words"]),
                        "Preprocessed Best Pass": str(ocr_stats["total_words"])
                    },
                    {
                        "Metric": "Mean OCR Confidence (%)",
                        "Raw Grayscale": str(raw_stats["avg_confidence"]),
                        "Preprocessed Best Pass": str(ocr_stats["avg_confidence"])
                    },
                    {
                        "Metric": "Median Confidence (%)",
                        "Raw Grayscale": str(raw_stats["median_confidence"]),
                        "Preprocessed Best Pass": str(ocr_stats["median_confidence"])
                    },
                    {
                        "Metric": "Low-Conf Tokens (<58%)",
                        "Raw Grayscale": str(raw_stats["low_conf_count"]),
                        "Preprocessed Best Pass": str(ocr_stats["low_conf_count"])
                    }
                ])
                st.table(cmp_df)

            with c_cmp2:
                st.markdown("#### OCR Token Confidence Distribution")
                confs = [t["confidence"] for t in ocr_stats.get("tokens", [])]
                if confs:
                    fig, ax = plt.subplots(figsize=(5.5, 2.8))
                    ax.hist(confs, bins=[0, 20, 40, 58, 75, 90, 100], color="#2563eb", edgecolor="#ffffff", alpha=0.88)
                    ax.axvline(58, color="#d97706", linestyle="--", linewidth=1.5, label="Manual Check Threshold (58%)")
                    ax.set_xlabel("Tesseract Word Confidence (%)")
                    ax.set_ylabel("Word Count")
                    ax.legend(fontsize=8)
                    ax.grid(axis="y", alpha=0.25)
                    fig.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)
                else:
                    st.caption("No OCR tokens extracted to plot.")


# =========================================================================
# TAB 4: EVALUATION & ABLATIONS
# =========================================================================
with tab_eval:
    st.markdown("### 📊 End-to-End Image Benchmark & Ablation Study")
    st.caption("Evaluates the live OpenCV + Tesseract + Semantic Zone Matcher + Uncertainty Gate pipeline across all 12 packaged-label images.")

    if "bench_cache" not in st.session_state or st.button("🔄 Re-Run End-to-End Image Benchmark"):
        with st.spinner("Running full computer vision & OCR benchmark across 12 test labels..."):
            st.session_state["bench_cache"] = ProjectEvaluator.run_benchmark(
                matcher=matcher,
                ocr_engine=ocr_engine,
                ml_clf=ml_classifier
            )

    bench = st.session_state["bench_cache"]
    metrics = bench["metrics"]

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Verdict Accuracy", f"{metrics['verdict_accuracy']}%")
    k2.metric("Allergen Precision", f"{metrics['precision']}%")
    k3.metric("Allergen Recall", f"{metrics['recall']}%")
    k4.metric("F1-Score", f"{metrics['f1_score']}%")
    k5.metric("Uncertain Recall", f"{metrics['uncertainty_recall']}%")
    k6.metric("Avg Latency", f"{metrics['avg_latency_ms']} ms")

    st.markdown("---")
    c_ab, c_cm = st.columns([1.25, 0.75])

    with c_ab:
        st.markdown("#### Ablation Study: Raw OCR vs Classical ML vs Proposed System")
        ab_df = pd.DataFrame(bench["ablations"])
        st.dataframe(ab_df, width="stretch", hide_index=True)

        fig_ab, ax_ab = plt.subplots(figsize=(6.4, 3.0))
        variants = ["Raw + Exact", "TF-IDF + LogReg", "Proposed System"]
        x = np.arange(len(variants))
        w = 0.26
        ax_ab.bar(x - w, ab_df["Allergen Precision (%)"], width=w, label="Precision (%)", color="#3b82f6")
        ax_ab.bar(x, ab_df["Allergen Recall (%)"], width=w, label="Recall (%)", color="#10b981")
        ax_ab.bar(x + w, ab_df["F1-Score (%)"], width=w, label="F1-Score (%)", color="#6366f1")
        ax_ab.set_xticks(x)
        ax_ab.set_xticklabels(variants)
        ax_ab.set_ylim(0, 115)
        ax_ab.set_ylabel("Score (%)")
        ax_ab.legend(loc="lower right", fontsize=8)
        ax_ab.grid(axis="y", alpha=0.25)
        fig_ab.tight_layout()
        st.pyplot(fig_ab)
        plt.close(fig_ab)

    with c_cm:
        st.markdown("#### Safety & Trap Summary")
        summary_df = pd.DataFrame([
            {"Metric": "True Positive Allergen Hits (TP)", "Value": str(metrics["tp"])},
            {"Metric": "False Alarms (FP)", "Value": str(metrics["fp"])},
            {"Metric": "Missed Allergens (FN)", "Value": str(metrics["fn"])},
            {"Metric": "False-Positive Traps Rejected", "Value": f"{metrics['tn_traps_passed']} / {metrics['tn_traps_total']} ({metrics['trap_rejection_rate']}%)"},
            {"Metric": "Degraded Labels Flagged Uncertain", "Value": f"{metrics['unable_to_verify_caught']} / {metrics['unable_to_verify_expected']}"},
            {"Metric": "Raw -> Preprocessed OCR Conf", "Value": f"{metrics['avg_raw_ocr_conf']}% → {metrics['avg_prep_ocr_conf']}%"}
        ])
        st.table(summary_df)

    st.markdown("#### Detailed Per-Image Test Results")
    st.dataframe(pd.DataFrame(bench["records"]), width="stretch", hide_index=True)

    st.markdown("#### Literature Review Comparison (Phase 1 Slides 3 & 5)")
    st.table(pd.DataFrame(bench["literature_comparison"]))
    st.caption("*Observations inferred from published abstracts where full evaluation figures were not stated.")


# =========================================================================
# TAB 5: ALLERGEN DB & SCAN HISTORY (SQLITE)
# =========================================================================
with tab_db:
    st.markdown("### 📚 SQLite Allergen Knowledge Base & Scan Audit History")

    db_col1, db_col2 = st.columns([1.15, 0.85])
    with db_col1:
        st.markdown("#### Search Tracked Synonyms, Chemical Names & INS Codes")
        q = st.text_input("Search taxonomy", placeholder="e.g. caseinate, maida, tahini, ovalbumin, E220, arachis")
        hits = db.search_synonyms(q)
        st.caption(f"Showing {len(hits)} matching entry(ies) across {len(available_allergens)} allergen categories.")
        if hits:
            st.dataframe(pd.DataFrame(hits), width="stretch", height=300, hide_index=True)

    with db_col2:
        st.markdown("#### Add Custom Synonym to SQLite")
        cat_choices = {v: k for k, v in available_allergens.items()}
        chosen_cat_label = st.selectbox("Target Allergen Category", list(cat_choices.keys()))
        new_syn = st.text_input("New Synonym / Regional Term / E-Number", placeholder="e.g. E1105 or khova")
        if st.button("➕ Add Synonym to Database", type="primary"):
            if db.add_custom_synonym(cat_choices[chosen_cat_label], new_syn):
                st.success(f"Added '{new_syn}' to {chosen_cat_label}!")
                matcher.reload_taxonomy(db.get_taxonomy())
                st.rerun()
            else:
                st.warning("Enter a valid synonym term.")

    st.markdown("---")
    st.markdown("#### Persistent Scan Audit Log (SQLite)")
    history_rows = db.get_scan_history(limit=100)
    if history_rows:
        hist_df = pd.DataFrame(history_rows)
        st.dataframe(hist_df, width="stretch", hide_index=True)
        h1, h2, _ = st.columns([0.25, 0.25, 0.5])
        with h1:
            csv_bytes = hist_df.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Export History CSV", csv_bytes, "scan_audit_history.csv", "text/csv", width="stretch")
        with h2:
            if st.button("🗑️ Clear Audit History", width="stretch"):
                db.clear_scan_history()
                st.rerun()
    else:
        st.info("No scan records logged yet. Run a scan in Tab 1 to record entries.")


# =========================================================================
# TAB 6: BCS586 ARCHITECTURE & VIVA GUIDE
# =========================================================================
with tab_viva:
    st.markdown("### 🎓 VTU Miniproject (BCS586) Architecture & Viva Reference")

    vc1, vc2 = st.columns(2)
    with vc1:
        st.markdown("#### Team & Institutional Details")
        st.table(pd.DataFrame([
            {"Field": "Institution", "Details": "Seshadripuram Institute of Technology, Kadakola, Mysuru – 571311"},
            {"Field": "Affiliation", "Details": "Visvesvaraya Technological University (VTU), Belagavi"},
            {"Field": "Department", "Details": "Artificial Intelligence & Machine Learning"},
            {"Field": "Course Code", "Details": "Miniproject (BCS586) — 2026–2027"},
            {"Field": "Project Guide", "Details": "Prof. Amitha S [Assistant Professor]"},
            {"Field": "Student 1", "Details": "Benaka Raj B (4PQ24AI004)"},
            {"Field": "Student 2", "Details": "Yashwanth N Raj (4PQ24AI031)"},
            {"Field": "Student 3", "Details": "Hayavadana S Hayagreev (4PQ24AI011)"}
        ]))

        st.markdown("#### Scope Fidelity Matrix (Phase 1 Slide 4)")
        st.markdown("""
        - **Included & Implemented:**
          - Label photo upload / webcam capture
          - OpenCV preprocessing (Canonical resize, Bilateral denoising, CLAHE, Projection deskewing, Adaptive threshold, Polarity inversion)
          - Multi-pass Tesseract OCR with word-level bounding boxes & confidence scoring
          - Text cleaning & semantic zone segmentation (`Ingredients`, `Contains`, `May Contain`, `Free-From`)
          - Multi-tier rule-based matching across 14 allergen categories + regional/chemical synonyms + SQLite storage
          - Visual bounding-box & inline evidence highlighting + explicit **`Unable to verify`** fallback
          - Optional Barcode lookup (Open Food Facts) & Expiry-date detection
        - **Explicitly Excluded (Safety & Scope Ethics):**
          - No medical advice or dietary prescription
          - No guarantee that any food product is "100% safe"
          - No black-box deep-learning models (100% interpretable local rules + classical TF-IDF/LogReg baseline comparison)
        """)

    with vc2:
        st.markdown("#### Proposed 7-Stage Pipeline (Phase 1 Slide 6)")
        st.code("""
1. Upload Label Image (Camera / Upload / Optional Barcode)
                        │
                        ▼
2. Image Preprocessing (OpenCV)
   • Canonical scale + Noise-suppressed Tenengrad quality check
   • Bilateral denoising + CLAHE + Projection-profile deskewing
   • Adaptive threshold & Polarity inversion (dark wrappers)
                        │
                        ▼
3. Multi-Pass OCR Extraction (Tesseract OEM 3)
   • Word bounding boxes + per-token confidence distribution
                        │
                        ▼
4. Text Cleaning & Semantic Zoning
   • Hyphen repair + Ingredients / Contains / May Contain / Free-From split
                        │
                        ▼
5. Ingredient–Allergen Matching (JSON + SQLite)
   • Compound disambiguation (e.g., Cocoa Butter ≠ Dairy)
   • Exact synonym + Safe Fuzzy OCR repair + Precautionary check
                        │
                        ▼
6. Verification & Uncertainty Handling
   • Triggers 'Unable to verify' on blurry, dark, or incomplete scans
                        │
                        ▼
7. Results Dashboard & Audit PDF
   • Potential allergen detected | No match in extracted text | Unable to verify
        """, language="text")

    st.markdown("---")
    st.markdown("#### Viva Defense Questions & Technical Answers")
    with st.expander("Q1: Why did naive Laplacian variance fail on noisy blurry labels, and how did you fix it?"):
        st.write(
            "Gaussian sensor noise artificially inflates raw Laplacian variance, making a blurry noisy label look 'sharp'. "
            "We apply a 5×5 Gaussian pre-smoothing pass before computing Laplacian variance and 95th-percentile Tenengrad Sobel gradient energy, "
            "combined with P98–P02 dynamic intensity span so crisp dark wrappers are not misclassified as underexposed."
        )
    with st.expander("Q2: How do you prevent false positives on phrases like 'Cocoa Butter', 'Oat Milk', or 'Gluten-Free'?"):
        st.write(
            "Step 4 (`LabelTextCleaner`) separates `Ingredients`, `Contains`, `May Contain`, and `Free-From` clauses so precautionary notices and negative claims "
            "are never treated as direct ingredients. `AllergenMatcher` also applies per-category compound exclusion masks (e.g., `cocoa butter` and `almond butter` are masked for dairy, "
            "while `almond` still triggers tree nuts) and guards fuzzy matching against the food vocabulary so `mustard` is never mutated into `custard`."
        )
    with st.expander("Q3: How does your system address the literature gap around uncertain OCR?"):
        st.write(
            "Systems like Kına (2025) and Hidayat & Hestiningsih (2025) force a binary output regardless of image clarity. "
            "Our 3-signal verification gate inspects image edge quality, OCR token confidence/alphabetic coherence, and structural word count, "
            "outputting an explicit **Unable to Verify** verdict with a manual text-correction editor whenever readability falls below threshold."
        )
