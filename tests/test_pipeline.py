"""
Comprehensive Unit & End-to-End Integration Test Suite for Smart Product Label & Allergen Checker
Seshadripuram Institute of Technology, Mysuru - AIML Miniproject (BCS586)
"""

import os
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.allergen_matcher import AllergenMatcher
from src.barcode_service import BarcodeService
from src.chemical_formula import ChemicalFormulaRecognizer
from src.database import AllergenDatabase
from src.evaluator import ProjectEvaluator
from src.expiry_detector import ExpiryDetector
from src.ml_classifier import ClassicalAllergenMLClassifier
from src.ocr_engine import OCREngine
from src.preprocessor import LabelPreprocessor
from src.report_generator import ReportGenerator
from src.text_cleaner import LabelTextCleaner


class TestAllergenCheckerSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matcher = AllergenMatcher()
        cls.ocr = OCREngine()
        cls.ml_clf = ClassicalAllergenMLClassifier()
        cls.samples_dir = PROJECT_ROOT / "data" / "sample_labels"

    def test_text_cleaner_hyphen_and_zones(self):
        raw = (
            "INGREDIENTS: Refined Wheat Flour, Sodium Case-\ninate, Cocoa Butter.\n"
            "ALLERGY ADVICE: Contains Wheat, Milk.\n"
            "May contain traces of Peanuts.\n"
            "FREE FROM SOY AND EGGS."
        )
        zones = LabelTextCleaner.segment_zones(raw)
        self.assertIn("caseinate", zones["cleaned_text"].lower())
        self.assertIn("sodium caseinate", zones["ingredients_text"].lower())
        self.assertIn("contains wheat", zones["contains_text"].lower())
        self.assertIn("may contain traces of peanuts", zones["precautionary_text"].lower())
        self.assertIn("free from soy", zones["free_from_text"].lower())

    def test_false_positive_traps_and_compound_exclusions(self):
        # 1. Must NOT trigger Milk on Cocoa Butter, Oat Milk, Coconut Milk, or Peanut Butter
        # 2. Must NOT trigger Milk on 'mustard' via fuzzy match ('mustard ≈ custard')
        # 3. Must NOT trigger Wheat on Buckwheat or Gluten-Free
        text = (
            "GLUTEN-FREE | DAIRY-FREE. "
            "INGREDIENTS: Oat Milk, Coconut Milk, Cocoa Butter, Almond Butter, "
            "Buckwheat Flour, Mustard Flour, Eggplant, Nutmeg, Water, Salt. "
            "FREE FROM MILK, SOY AND WHEAT."
        )
        all_keys = list(self.matcher.get_available_allergens().keys())
        res = self.matcher.analyze(text, all_keys, enable_fuzzy=True)
        matched_cats = {m["category_key"] for m in res["matches"]}
        self.assertEqual(matched_cats, {"tree_nuts", "mustard"})

    def test_precautionary_not_classified_as_direct_ingredient(self):
        text = (
            "INGREDIENTS: Sugar, Cocoa Mass, Cocoa Butter, Soya Lecithin. "
            "May contain traces of milk and peanuts."
        )
        res = self.matcher.analyze(text, ["milk", "peanuts", "soy", "tree_nuts"])
        matched_cats = {m["category_key"] for m in res["matches"]}
        self.assertEqual(matched_cats, {"soy"})
        self.assertEqual(len(res["precautionary"]), 1)
        self.assertTrue(res["precautionary"][0]["affects_profile"])
        self.assertEqual(res["precautionary"][0]["affected_category_keys"], ["milk", "peanuts"])

    def test_fuzzy_ocr_typo_recovery(self):
        text = "INGREDIENTS: Sugar, Palm Oil, Sodium Caselnate, S0ya Lecithin, Salt."
        res = self.matcher.analyze(text, ["milk", "soy"], enable_fuzzy=True, fuzzy_threshold=82.0)
        matched_cats = {m["category_key"] for m in res["matches"]}
        self.assertEqual(matched_cats, {"milk", "soy"})

    def test_custom_watch_term_is_reported_and_marks_advisory(self):
        text = "INGREDIENTS: Sugar, Caffeine, Cocoa. May contain monk fruit."
        res = self.matcher.analyze(text, ["milk"], custom_keywords=["caffeine", "monk fruit"])
        custom_matches = [m for m in res["matches"] if m["category_key"] == "custom"]
        self.assertEqual([m["matched_term"] for m in custom_matches], ["caffeine"])
        self.assertEqual(custom_matches[0]["match_type"], "User Custom Keyword")
        self.assertIn("caffeine", res["flagged_words"])
        self.assertEqual(res["precautionary"][0]["affected_category_keys"], ["custom"])
        self.assertIn("monk fruit", res["precautionary_words"])

    def test_chemical_formula_normalization_and_safe_allergen_mapping(self):
        text = (
            "INGREDIENTS: (C₆H₁₀O₅)ₙ, C₁₂H₂₂O₁₁, NaCl, KIO₃, "
            "NaHCO₃, NH₄HCO₃, Na₂S₂O₅, Ca(H₂PO₄)₂."
        )
        formulae = ChemicalFormulaRecognizer.extract(text)
        by_formula = {f["formula"]: f for f in formulae}

        self.assertIn("(C6H10O5)n", by_formula)
        self.assertEqual(by_formula["(C6H10O5)n"]["display_formula"], "(C₆H₁₀O₅)n")
        self.assertTrue(by_formula["C12H22O11"]["source_ambiguous"])
        self.assertEqual(by_formula["Na2S2O5"]["allergen_key"], "sulfites")
        self.assertEqual(by_formula["Ca(H2PO4)2"]["name"], "Monocalcium phosphate")

        # Formulae with ambiguous food sources must not fabricate a milk result;
        # sodium metabisulfite is specific enough to flag selected sulfites.
        result = self.matcher.analyze(text, ["milk", "sulfites"])
        matched = {(m["category_key"], m["match_type"]) for m in result["matches"]}
        self.assertIn(("sulfites", "Chemical Formula Alias"), matched)
        self.assertNotIn(("milk", "Chemical Formula Alias"), matched)

    def test_claim_contradiction_alert(self):
        text = "DAIRY-FREE SNACK. INGREDIENTS: Sugar, Sodium Caseinate, Palm Oil."
        res = self.matcher.analyze(text, ["milk"])
        self.assertEqual(res["verdict"], "POTENTIAL_ALLERGEN_DETECTED")
        self.assertTrue(res["contradictions"])

    def test_preprocessor_quality_and_coordinates(self):
        clean_img = cv2.imread(str(self.samples_dir / "1_choco_biscuit_dairy_soy.png"))
        blurry_img = cv2.imread(str(self.samples_dir / "4_degraded_blurry_label.png"))
        dark_img = cv2.imread(str(self.samples_dir / "6_dark_chocolate_cocoa_butter.png"))

        q_clean = LabelPreprocessor.estimate_quality(clean_img)
        q_blurry = LabelPreprocessor.estimate_quality(blurry_img)
        q_dark = LabelPreprocessor.estimate_quality(dark_img)

        self.assertTrue(q_clean["is_viable"])
        self.assertEqual(q_clean["status"], "Good")
        self.assertFalse(q_blurry["is_viable"])
        self.assertEqual(q_blurry["status"], "Degraded")
        self.assertTrue(q_dark["is_viable"])

        # Coordinate consistency on oversized image (>1600px)
        big = cv2.resize(clean_img, (2400, 1500), interpolation=cv2.INTER_CUBIC)
        canonical, candidates, _ = LabelPreprocessor.prepare_ocr_bundle(big)
        self.assertEqual(canonical.shape[:2], candidates["deskewed_clahe"].shape[:2])

    def test_expiry_detector_formats_and_ocr_repairs(self):
        ref = date(2026, 11, 28)
        exp_res = ExpiryDetector.detect_dates("MFD: 01/01/2026 EXP: 15/O1/2026", reference_date=ref)
        self.assertEqual(exp_res["status"], "EXPIRED")
        self.assertEqual(exp_res["expiry_date"], "15-Jan-2026")

        valid_res = ExpiryDetector.detect_dates("PKD: 10/02/2026 USE BY: 10/02/2028", reference_date=ref)
        self.assertEqual(valid_res["status"], "SAFE_SHELF_LIFE")

        rel_res = ExpiryDetector.detect_dates("PKD: 01/11/2026 Best before 6 months from PKD", reference_date=ref)
        self.assertEqual(rel_res["status"], "SAFE_SHELF_LIFE")

    def test_barcode_ean13_roundtrip_and_offline_lookup(self):
        code = "3017620422003"
        img = BarcodeService.generate_ean13_image(code)
        self.assertIsNotNone(img)
        decoded, annotated = BarcodeService.detect_barcode_from_image(img)
        self.assertEqual(decoded, code)
        self.assertIsNotNone(annotated)

        prod = BarcodeService.lookup_product(code, allow_network=False)
        self.assertEqual(prod["status"], "success")
        self.assertIn("Nutella", prod["product_name"])

    def test_sqlite_database_profiles_synonyms_and_history(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = os.path.join(tmpdir, "test.db")
            db = AllergenDatabase(db_path=db_file)
            self.assertGreater(db.get_synonym_counts()["milk"], 30)

            self.assertTrue(db.add_custom_synonym("milk", "lactoserum_custom_test"))
            hits = db.search_synonyms("lactoserum_custom_test")
            self.assertEqual(len(hits), 1)

            self.assertTrue(db.save_profile("Test Profile", ["milk", "soy"], ["gelatin"]))
            profs = db.list_profiles()
            self.assertIn("Test Profile", profs)

            row_id = db.log_scan(
                source_type="UnitTest",
                product_name="Test Cookie",
                engine_mode="Rule+Fuzzy",
                verdict="POTENTIAL_ALLERGEN_DETECTED",
                matched_categories=["Milk & Dairy"],
                matched_terms=["whey"],
                precautionary_count=1,
                ocr_avg_conf=93.5,
                quality_score=95,
                summary="Detected Milk & Dairy via whey.",
                profile_name="Big 5 Common",
                active_allergens=["milk", "soy"],
                custom_keywords=["gelatin"],
                fuzzy_threshold=84.0,
                matches=[{"category_key": "milk", "category_name": "Milk & Dairy", "matched_term": "whey", "match_type": "Exact Synonym", "confidence_score": 100.0}],
                precautionary=[{"phrase": "May contain peanuts", "affects_profile": False}],
                contradictions=["Label claims dairy-free yet whey was found."],
                uncertainty_reasons=[],
                chemical_formulas=[{"formula": "Na2S2O5", "name": "Sodium metabisulfite"}],
                extracted_text="INGREDIENTS: Sugar, Whey Powder. May contain peanuts.",
                cleaned_text="Sugar, Whey Powder.",
                ocr_stats={"total_words": 8, "avg_confidence": 93.5},
                quality_stats={"score": 95, "status": "Good", "issues": []},
                ml_probs={"milk": 0.92},
                evidence_image_b64="data:image/jpeg;base64,ZmFrZQ==",
            )
            self.assertGreater(row_id, 0)
            self.assertEqual(len(db.get_scan_history()), 1)
            detailed = db.get_scan_history_detailed(include_images=False)
            self.assertEqual(len(detailed), 1)
            self.assertEqual(detailed[0]["profile_name"], "Big 5 Common")
            self.assertEqual(detailed[0]["matches"][0]["matched_term"], "whey")
            self.assertEqual(detailed[0]["contradictions"][0], "Label claims dairy-free yet whey was found.")
            self.assertTrue(detailed[0]["has_image"])
            self.assertNotIn("evidence_image", detailed[0])

            full_rec = db.get_scan_record(row_id)
            self.assertIsNotNone(full_rec)
            self.assertEqual(full_rec["evidence_image"], "data:image/jpeg;base64,ZmFrZQ==")
            self.assertEqual(full_rec["extracted_text"], "INGREDIENTS: Sugar, Whey Powder. May contain peanuts.")
            self.assertTrue(db.delete_scan_record(row_id))
            self.assertEqual(len(db.get_scan_history()), 0)

    def test_legacy_sqlite_scan_history_migration(self):
        import sqlite3
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = os.path.join(tmpdir, "legacy.db")
            with sqlite3.connect(db_file) as conn:
                conn.execute("""
                    CREATE TABLE scan_history (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        scanned_at TEXT NOT NULL,
                        source_type TEXT NOT NULL,
                        product_name TEXT NOT NULL,
                        engine_mode TEXT NOT NULL,
                        verdict TEXT NOT NULL,
                        matched_categories_json TEXT NOT NULL,
                        matched_terms_json TEXT NOT NULL,
                        precautionary_count INTEGER NOT NULL DEFAULT 0,
                        ocr_avg_conf REAL,
                        quality_score INTEGER,
                        expiry_date TEXT,
                        expiry_status TEXT
                    )
                """)
                conn.execute("""
                    INSERT INTO scan_history (
                        scanned_at, source_type, product_name, engine_mode, verdict,
                        matched_categories_json, matched_terms_json, precautionary_count,
                        ocr_avg_conf, quality_score, expiry_date, expiry_status
                    ) VALUES ('2026-12-06 16:00:00', 'Image Upload', 'legacy.png', 'Rule+Fuzzy',
                              'POTENTIAL_ALLERGEN_DETECTED', '["Milk & Dairy"]', '["lactose"]', 0, 94.1, 100, NULL, 'NOT_DETECTED')
                """)
            db = AllergenDatabase(db_path=db_file)
            rows = db.get_scan_history_detailed()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["matched_terms"], ["lactose"])
            self.assertFalse(rows[0]["is_detailed"])

    def test_classical_ml_baseline_predictions(self):
        probs = self.ml_clf.predict_probabilities("sodium caseinate whey protein skimmed milk powder soya lecithin")
        self.assertGreater(probs["milk"], 0.5)
        self.assertGreater(probs["soy"], 0.5)
        self.assertLess(probs["peanuts"], 0.4)

    def test_pdf_report_generation_with_embedded_image(self):
        sample_pil = Image.open(self.samples_dir / "1_choco_biscuit_dairy_soy.png")
        res = self.matcher.analyze("INGREDIENTS: Wheat Flour, Sodium Caseinate, Soya Lecithin.", ["milk", "soy", "wheat_gluten"])
        pdf_bytes = ReportGenerator.generate_pdf(
            analysis_result=res,
            ocr_stats={"avg_confidence": 92.5},
            quality_stats={"score": 95, "status": "Good"},
            date_stats={"expiry_date": "15-Dec-2026", "status_message": "Expiring soon"},
            product_label_name="Test Biscuit",
            evidence_pil_image=sample_pil
        )
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        self.assertGreater(len(pdf_bytes), 5000)

    def test_end_to_end_benchmark_metrics(self):
        bench = ProjectEvaluator.run_benchmark(self.matcher, ocr_engine=self.ocr, ml_clf=self.ml_clf)
        m = bench["metrics"]
        self.assertEqual(m["total_samples"], 12)
        self.assertEqual(m["fn"], 0)
        self.assertEqual(m["fp"], 0)
        self.assertEqual(m["verdict_accuracy"], 100.0)
        self.assertEqual(m["uncertainty_recall"], 100.0)
        self.assertEqual(m["trap_rejection_rate"], 100.0)


if __name__ == "__main__":
    unittest.main()
