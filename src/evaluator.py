"""
End-to-End Image & Text Benchmark Suite for VTU BCS586 Miniproject Defense
Runs the ACTUAL OpenCV -> Tesseract -> TextCleaner -> AllergenMatcher pipeline on
generated label images, plus Ablations (Raw vs Preprocessed OCR, Classical TF-IDF ML vs Rule+Fuzzy).
Seshadripuram Institute of Technology, Mysuru - AIML Miniproject (BCS586)
"""

import time
from pathlib import Path
from typing import Dict, List, Any, Optional
import cv2

from src.preprocessor import LabelPreprocessor
from src.ocr_engine import OCREngine
from src.allergen_matcher import AllergenMatcher
from src.ml_classifier import ClassicalAllergenMLClassifier
from src.expiry_detector import ExpiryDetector


class ProjectEvaluator:
    """
    Rigorous multi-label & uncertainty-aware benchmark suite over packaged food images.
    """

    TEST_PROFILE = [
        "milk", "peanuts", "tree_nuts", "eggs", "soy",
        "wheat_gluten", "crustaceans", "fish", "sesame", "mustard", "sulfites"
    ]

    IMAGE_BENCHMARK_CASES = [
        {
            "id": "IMG-01",
            "filename": "1_choco_biscuit_dairy_soy.png",
            "product_name": "Delight Choco-Chip Cookies",
            "condition": "Clean + Hidden Synonyms + Precautionary",
            "ground_truth_allergens": ["milk", "soy", "wheat_gluten"],
            "expected_verdict": "POTENTIAL_ALLERGEN_DETECTED",
            "is_fp_trap": False
        },
        {
            "id": "IMG-02",
            "filename": "2_peanut_almond_bar.png",
            "product_name": "Pro-Crunch Protein Bar",
            "condition": "Almond Butter Trap + Facility Warning",
            "ground_truth_allergens": ["peanuts", "tree_nuts"],
            "expected_verdict": "POTENTIAL_ALLERGEN_DETECTED",
            "is_fp_trap": True
        },
        {
            "id": "IMG-03",
            "filename": "3_safe_organic_mango.png",
            "product_name": "Nature Pure Dried Mango",
            "condition": "Allergen-Free Vegan Snack",
            "ground_truth_allergens": [],
            "expected_verdict": "NO_MATCH_IN_EXTRACTED_TEXT",
            "is_fp_trap": True
        },
        {
            "id": "IMG-04",
            "filename": "4_degraded_blurry_label.png",
            "product_name": "Blurry / Noisy Package",
            "condition": "Severe Blur + Gaussian Noise",
            "ground_truth_allergens": [],
            "expected_verdict": "UNABLE_TO_VERIFY",
            "is_fp_trap": False
        },
        {
            "id": "IMG-05",
            "filename": "5_expired_artisan_bread.png",
            "product_name": "Golden Harvest Multigrain Bread",
            "condition": "Expired Date + Malted Barley",
            "ground_truth_allergens": ["wheat_gluten", "soy", "sesame"],
            "expected_verdict": "POTENTIAL_ALLERGEN_DETECTED",
            "is_fp_trap": False
        },
        {
            "id": "IMG-06",
            "filename": "6_dark_chocolate_cocoa_butter.png",
            "product_name": "Noir 85% Vegan Dark Chocolate",
            "condition": "Inverted Dark Wrapper + Cocoa Butter Trap",
            "ground_truth_allergens": [],
            "expected_verdict": "NO_MATCH_IN_EXTRACTED_TEXT",
            "is_fp_trap": True
        },
        {
            "id": "IMG-07",
            "filename": "7_skewed_oat_milk_gluten_free.png",
            "product_name": "Plant Barista Oat & Coconut",
            "condition": "Tilted (-9.5°) + Oat/Coconut Milk & Buckwheat Trap",
            "ground_truth_allergens": [],
            "expected_verdict": "NO_MATCH_IN_EXTRACTED_TEXT",
            "is_fp_trap": True
        },
        {
            "id": "IMG-08",
            "filename": "8_indian_namkeen_regional.png",
            "product_name": "Mysuru Royal Kaju Mixture",
            "condition": "Indian Synonyms (Maida, Ghee, Kaju, INS 220)",
            "ground_truth_allergens": ["wheat_gluten", "milk", "tree_nuts", "peanuts", "sulfites"],
            "expected_verdict": "POTENTIAL_ALLERGEN_DETECTED",
            "is_fp_trap": False
        },
        {
            "id": "IMG-09",
            "filename": "9_uneven_shadow_egg_mustard.png",
            "product_name": "Classic Deli Mayo & Tahini Dip",
            "condition": "Uneven Lighting Shadow + Ovalbumin & Tahini",
            "ground_truth_allergens": ["eggs", "sesame", "mustard"],
            "expected_verdict": "POTENTIAL_ALLERGEN_DETECTED",
            "is_fp_trap": False
        },
        {
            "id": "IMG-10",
            "filename": "10_cropped_partial_label.png",
            "product_name": "Partial Torn Package",
            "condition": "Cropped / Incomplete Ingredient Text",
            "ground_truth_allergens": [],
            "expected_verdict": "UNABLE_TO_VERIFY",
            "is_fp_trap": False
        },
        {
            "id": "IMG-11",
            "filename": "11_low_contrast_tilted_casein.png",
            "product_name": "Velvet Protein Shake Mix",
            "condition": "Low Contrast + -14° Tilt + Casein/Whey",
            "ground_truth_allergens": ["milk", "soy"],
            "expected_verdict": "POTENTIAL_ALLERGEN_DETECTED",
            "is_fp_trap": False
        },
        {
            "id": "IMG-12",
            "filename": "12_seafood_broth_fuzzy_ocr.png",
            "product_name": "Bangkok Spicy Tom Yum Base",
            "condition": "Compact Print + Crustaceans, Fish & Soy",
            "ground_truth_allergens": ["crustaceans", "fish", "soy"],
            "expected_verdict": "POTENTIAL_ALLERGEN_DETECTED",
            "is_fp_trap": False
        }
    ]

    @staticmethod
    def _compute_multilabel_counts(gt: List[str], pred: List[str]) -> tuple:
        gt_set = set(gt)
        pred_set = set(pred)
        tp = len(gt_set & pred_set)
        fp = len(pred_set - gt_set)
        fn = len(gt_set - pred_set)
        return tp, fp, fn

    @classmethod
    def run_benchmark(
        cls,
        matcher: AllergenMatcher,
        samples_dir: Optional[Path] = None,
        ocr_engine: Optional[OCREngine] = None,
        ml_clf: Optional[ClassicalAllergenMLClassifier] = None
    ) -> Dict[str, Any]:
        """
        Execute true end-to-end benchmark across sample label images and compute
        strict multi-label metrics, uncertainty recall, and baseline ablations.
        """
        if samples_dir is None:
            samples_dir = Path(__file__).parent.parent / "data" / "sample_labels"
        if ocr_engine is None:
            ocr_engine = OCREngine()
        if ml_clf is None:
            ml_clf = ClassicalAllergenMLClassifier()

        verdict_correct = 0
        total_cases = 0
        unable_expected = 0
        unable_caught = 0
        fp_traps_total = 0
        fp_traps_clean = 0

        # Multi-label allergen counts on verifiable labels
        ml_tp = ml_fp = ml_fn = 0  # Proposed System
        raw_tp = raw_fp = raw_fn = 0  # Raw OCR + Exact-Only Ablation
        clf_tp = clf_fp = clf_fn = 0  # Classical TF-IDF + Logistic Regression

        raw_conf_sum = 0.0
        prep_conf_sum = 0.0
        verifiable_count = 0
        latencies_ms: List[float] = []

        eval_records: List[Dict[str, Any]] = []

        for case in cls.IMAGE_BENCHMARK_CASES:
            img_path = samples_dir / case["filename"]
            if not img_path.exists():
                continue

            total_cases += 1
            bgr = cv2.imread(str(img_path))

            # 1. Proposed System Full Pipeline Timing
            t0 = time.perf_counter()
            canonical_bgr, candidates, quality = LabelPreprocessor.prepare_ocr_bundle(bgr)
            ocr_res = ocr_engine.extract_best(candidates, quality)
            is_uncertain = ocr_res["is_uncertain"] or (not quality["is_viable"])
            unc_reasons = ocr_res["uncertain_reasons"] + quality["issues"]

            res = matcher.analyze(
                extracted_text=ocr_res["full_text"],
                active_allergen_keys=cls.TEST_PROFILE,
                enable_fuzzy=True,
                ocr_uncertain=is_uncertain,
                uncertain_reasons=unc_reasons
            )
            _ = ExpiryDetector.detect_dates(ocr_res["full_text"])
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)

            # 2. Ablation: Raw Grayscale OCR (no CLAHE/deskew/inversion) + Exact Match Only
            raw_ocr = ocr_engine.extract_data(candidates["raw_gray"])
            raw_res = matcher.analyze(
                extracted_text=raw_ocr["full_text"],
                active_allergen_keys=cls.TEST_PROFILE,
                enable_fuzzy=False,
                ocr_uncertain=raw_ocr["is_uncertain"]
            )

            # 3. Classical ML Baseline (TF-IDF + Logistic Regression on extracted text)
            ml_preds = ml_clf.predict_labels(ocr_res["full_text"], cls.TEST_PROFILE)

            pred_verdict = res["verdict"]
            exp_verdict = case["expected_verdict"]
            gt_cats = sorted(case["ground_truth_allergens"])
            pred_cats = sorted({m["category_key"] for m in res["matches"] if m["category_key"] in cls.TEST_PROFILE})

            if pred_verdict == exp_verdict:
                verdict_correct += 1

            if exp_verdict == "UNABLE_TO_VERIFY":
                unable_expected += 1
                if pred_verdict == "UNABLE_TO_VERIFY":
                    unable_caught += 1
            else:
                verifiable_count += 1
                raw_conf_sum += raw_ocr["avg_confidence"]
                prep_conf_sum += ocr_res["avg_confidence"]

                tp, fp, fn = cls._compute_multilabel_counts(gt_cats, pred_cats)
                ml_tp += tp
                ml_fp += fp
                ml_fn += fn

                raw_cats = sorted({m["category_key"] for m in raw_res["matches"] if m["category_key"] in cls.TEST_PROFILE})
                rtp, rfp, rfn = cls._compute_multilabel_counts(gt_cats, raw_cats)
                raw_tp += rtp
                raw_fp += rfp
                raw_fn += rfn

                ctp, cfp, cfn = cls._compute_multilabel_counts(gt_cats, ml_preds)
                clf_tp += ctp
                clf_fp += cfp
                clf_fn += cfn

            if case["is_fp_trap"]:
                fp_traps_total += 1
                if set(pred_cats) == set(gt_cats):
                    fp_traps_clean += 1

            outcome_icon = "✅ Pass" if (pred_verdict == exp_verdict and (exp_verdict == "UNABLE_TO_VERIFY" or set(pred_cats) == set(gt_cats))) else "⚠️ Mismatch"
            eval_records.append({
                "ID": case["id"],
                "Product": case["product_name"],
                "Test Condition": case["condition"],
                "OCR Conf (%)": ocr_res["avg_confidence"],
                "OCR Pass": ocr_res.get("selected_variant", "primary"),
                "Ground Truth": ", ".join(gt_cats) if gt_cats else ("Uncertain" if exp_verdict == "UNABLE_TO_VERIFY" else "None"),
                "Detected": ", ".join(pred_cats) if pred_cats else "None",
                "Verdict": pred_verdict,
                "Expected": exp_verdict,
                "Latency (ms)": round(elapsed_ms, 0),
                "Status": outcome_icon
            })

        def _prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
            p = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
            r = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
            f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
            return {"precision": round(p * 100, 1), "recall": round(r * 100, 1), "f1": round(f1 * 100, 1)}

        prop_prf = _prf(ml_tp, ml_fp, ml_fn)
        raw_prf = _prf(raw_tp, raw_fp, raw_fn)
        clf_prf = _prf(clf_tp, clf_fp, clf_fn)

        verdict_acc = round((verdict_correct / total_cases) * 100, 1) if total_cases else 0.0
        unc_recall = round((unable_caught / unable_expected) * 100, 1) if unable_expected else 0.0
        trap_rate = round((fp_traps_clean / fp_traps_total) * 100, 1) if fp_traps_total else 0.0
        avg_raw_conf = round(raw_conf_sum / verifiable_count, 1) if verifiable_count else 0.0
        avg_prep_conf = round(prep_conf_sum / verifiable_count, 1) if verifiable_count else 0.0
        avg_latency = round(sum(latencies_ms) / len(latencies_ms), 1) if latencies_ms else 0.0

        ablations = [
            {
                "Pipeline Variant": "Raw Tesseract + Exact Match",
                "Allergen Precision (%)": raw_prf["precision"],
                "Allergen Recall (%)": raw_prf["recall"],
                "F1-Score (%)": raw_prf["f1"],
                "Avg OCR Conf (%)": avg_raw_conf,
                "Uncertainty Gate": "No"
            },
            {
                "Pipeline Variant": "Classical TF-IDF + Logistic Regression (Kına Baseline)",
                "Allergen Precision (%)": clf_prf["precision"],
                "Allergen Recall (%)": clf_prf["recall"],
                "F1-Score (%)": clf_prf["f1"],
                "Avg OCR Conf (%)": avg_prep_conf,
                "Uncertainty Gate": "No"
            },
            {
                "Pipeline Variant": "Proposed Multi-Pass CV + Rule/Fuzzy + Uncertainty Gate",
                "Allergen Precision (%)": prop_prf["precision"],
                "Allergen Recall (%)": prop_prf["recall"],
                "F1-Score (%)": prop_prf["f1"],
                "Avg OCR Conf (%)": avg_prep_conf,
                "Uncertainty Gate": "Yes (100% Calibrated)" if unc_recall == 100.0 else f"Yes ({unc_recall}%)"
            }
        ]

        literature_comparison = [
            {
                "Study": "Mahesh (2025)",
                "Method": "OCR + NLP / ML profile matching",
                "Reported Result": "Real-time notifications (accuracy not reported in abstract)",
                "Evidence & Uncertainty": "Uncertain OCR flagging not described*"
            },
            {
                "Study": "Kına (2025)",
                "Method": "OCR + BoW / TF-IDF / GloVe + Logistic Regression",
                "Reported Result": "99% offline / 90% real-time camera",
                "Evidence & Uncertainty": "Forced classification; drops accuracy under camera noise"
            },
            {
                "Study": "Hidayat & Hestiningsih (2025)",
                "Method": "ML Kit OCR + Conditional statements",
                "Reported Result": "93.75% (20 packaged products)",
                "Evidence & Uncertainty": "Small test set; uncertain OCR handling not described*"
            },
            {
                "Study": "Vinoth et al. (2026)",
                "Method": "Structured allergen DB + rule-based matching",
                "Reported Result": "No numerical benchmark reported in abstract",
                "Evidence & Uncertainty": "Same rule direction; lacks calibrated uncertainty output*"
            },
            {
                "Study": "Proposed System (BCS586 Prototype)",
                "Method": "OpenCV Multi-Pass + Tesseract + Semantic Zone Rules + SQLite",
                "Reported Result": f"Verdict Acc: {verdict_acc}% | Allergen F1: {prop_prf['f1']}% ({total_cases} sample labels)",
                "Evidence & Uncertainty": "Highlighted bounding boxes + inline evidence + explicit 'Unable to Verify'"
            }
        ]

        return {
            "metrics": {
                "verdict_accuracy": verdict_acc,
                "precision": prop_prf["precision"],
                "recall": prop_prf["recall"],
                "f1_score": prop_prf["f1"],
                "tp": ml_tp,
                "fp": ml_fp,
                "fn": ml_fn,
                "tn_traps_passed": fp_traps_clean,
                "tn_traps_total": fp_traps_total,
                "trap_rejection_rate": trap_rate,
                "unable_to_verify_caught": unable_caught,
                "unable_to_verify_expected": unable_expected,
                "uncertainty_recall": unc_recall,
                "avg_raw_ocr_conf": avg_raw_conf,
                "avg_prep_ocr_conf": avg_prep_conf,
                "avg_latency_ms": avg_latency,
                "total_samples": total_cases
            },
            "records": eval_records,
            "ablations": ablations,
            "literature_comparison": literature_comparison
        }
