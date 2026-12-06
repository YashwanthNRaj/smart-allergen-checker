# Smart Product Label and Allergen Checker 🛡️

**Department of Artificial Intelligence & Machine Learning**  
**Seshadripuram Institute of Technology (SIT), Kadakola, Mysuru – 571311**  
*Affiliated to Visvesvaraya Technological University (VTU), Belagavi*  
**Course Code:** Miniproject (BCS586) | **Academic Year:** 2026–2027  
**Team:** Benaka Raj B (`4PQ24AI004`), Yashwanth N Raj (`4PQ24AI031`), Hayavadana S Hayagreev (`4PQ24AI011`)  
**Guide:** Prof. Amitha S *(Assistant Professor)*

---

## 📌 Project Overview & Scope Alignment

Packaged food ingredient lists are frequently printed in small text and hide allergens behind chemical, regional, or INS names (e.g., *sodium caseinate* or *ghee* for milk; *ovalbumin* for egg; *arachis* or *moongphali* for peanut; *maida* or *vital wheat gluten* for wheat; *INS 220* for sulfites). Reading labels automatically with OCR also introduces safety risks when blurry or skewed packaging causes misread text.

This prototype implements the complete **7-stage local architecture** proposed in BCS586 Phase 1:
1. **100% Local, Open-Source Execution** — Zero paid API keys or cloud dependencies for label scanning.
2. **Adaptive OpenCV Preprocessing (`src/preprocessor.py`)** — Canonical resolution scaling, noise-suppressed Tenengrad/Laplacian blur detection, P98–P02 contrast analysis, bilateral denoising, CLAHE enhancement, projection-profile deskewing, adaptive thresholding, and polarity inversion for dark wrappers.
3. **Multi-Pass Tesseract OCR (`src/ocr_engine.py`)** — Evaluates candidate passes, tracks per-token bounding boxes and confidence scores, and overlays pixel-accurate red/amber/blue visual evidence.
4. **Semantic Text Cleaning & Zoning (`src/text_cleaner.py`)** — Repairs hyphenated line breaks and segments `Ingredients`, `Contains`, `May Contain` (precautionary), and `Free-From` clauses.
5. **Precision Rule & Fuzzy Engine (`src/allergen_matcher.py`)** — Covers 14 major allergen categories (with Indian/FSSAI & INS synonyms), compound disambiguation (`cocoa butter` ≠ dairy, `oat milk` ≠ dairy), negation guards, vocabulary-safe fuzzy OCR repair, and inline HTML evidence highlighting.
6. **Calibrated Uncertainty Gate (`Unable to Verify`)** — Refuses to guess on blurry, low-contrast, or torn labels and provides an interactive manual text-verification editor.
7. **SQLite Persistence & Optional Modules (`src/database.py`, `src/barcode_service.py`, `src/expiry_detector.py`)** — Stores editable allergen synonyms, custom user allergy profiles, scan audit history, optional Open Food Facts barcode lookup, shelf-life date parsing, and downloadable PDF audit reports (`src/report_generator.py`).
8. **End-to-End Evaluation & Classical ML Baseline (`src/evaluator.py`, `src/ml_classifier.py`)** — Benchmarks the full OpenCV → OCR → Matching pipeline across 12 test label images with ablations against Raw OCR and a Classical TF-IDF + Logistic Regression baseline (no deep-learning models).

> **Safety Notice:** This tool supports careful food label reading by showing matched text and flagging uncertain OCR results. It does **not** provide medical advice and does **not** guarantee that any product is safe.

---

## 🚀 Quickstart

### Prerequisites
- macOS, Linux, or Windows
- Python 3.11+
- Tesseract OCR (`brew install tesseract` on macOS, `sudo apt install tesseract-ocr` on Ubuntu)

### Launch Dashboard
```bash
./run_allergen_checker.sh
```
Or manually:
```bash
cd smart_allergen_checker
./venv/bin/streamlit run app.py
```
Open **`http://localhost:8501`**.

### Run Automated Tests & Benchmark
```bash
cd smart_allergen_checker
./venv/bin/python -m unittest discover -s tests -v
```
