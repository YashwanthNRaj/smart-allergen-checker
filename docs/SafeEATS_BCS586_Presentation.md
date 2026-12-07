# SafeEATS — BCS586 Phase 2 / Final Presentation (SIT Mysuru)

## Slide 1: Title Slide
- **Institution:** Seshadripuram Institute of Technology, Mysuru (Affiliated to VTU, Belagavi)
- **Department:** Department of Artificial Intelligence & Machine Learning (`BCS586` – Phase 2 / Final Presentation)
- **Title:** **SafeEATS — Smart Product Label & Allergen Checker**
- **Guide:** Prof. Amitha S, Assistant Professor, Dept. of AI & ML
- **Students:**
  1. Benaka Raj B (`4PQ24AI004`)
  2. Yashwanth N Raj (`4PQ24AI031`)
  3. Hayavadana S Hayagreev (`4PQ24AI011`)
- **Academic Year:** 2026–2027

## Slide 2: Introduction — Problem Statement & Objectives
- **Problem Statement:** Allergic consumers face hidden chemical/regional/INS allergen names (*sodium caseinate*, *ghee*, *ovalbumin*, *maida*, *kaju*, *INS 220*). Phase 1 identified that naive OCR fails on blurry, skewed, shadowed, or dark wrappers, triggers false positives (*cocoa butter*, *oat milk*), and guesses silently on unreadable labels.
- **Main Objective:** Build a local-first, explainable, uncertainty-aware food label & allergen verification system.
- **Specific Objectives:** (1) Adaptive OpenCV + multi-pass Tesseract OCR; (2) Semantic zoning & RapidFuzz disambiguation across 33 allergens; (3) Calibrated `UNABLE_TO_VERIFY` safety gate, visual bounding boxes, SQLite history & PDF audit reports.

## Slide 3: Algorithm / Methodology — Chosen Method & Working Steps
- **Method:** Adaptive OpenCV Preprocessing + Parallel Multi-Pass Tesseract OCR + Semantic Rule & RapidFuzz Engine (+ TF-IDF Logistic Regression baseline).
- **Working Steps:**
  1. **Input & Quality:** Resolution normalization (`1200–1800px`), Tenengrad/Laplacian blur & P98–P02 contrast check.
  2. **Pre-processing:** Bilateral denoise, CLAHE, illumination flattening (`flat_norm`), deskewing, dark-wrapper inversion.
  3. **OCR & Zoning:** Parallel Tesseract (`OMP_THREAD_LIMIT=1`), hyphen repair & 4-zone clause splitting (`Ingredients`, `Contains`, `May Contain`, `Free-From`).
  4. **Match & Audit:** Compound exclusions, RapidFuzz typo repair, SQLite logging & ReportLab PDF export.

## Slide 4: Tools & Technologies Used
- **Languages:** Python 3.11, TypeScript, SQL
- **Frameworks:** Starlette + Uvicorn (`asyncio.to_thread`), React 18, Tailwind CSS, Three.js / R3F, Framer Motion, Streamlit
- **Libraries:** `opencv-python-headless`, `pytesseract`, `rapidfuzz`, `reportlab`, `numpy`, `pandas`, `requests`
- **Database & DevOps:** SQLite 3 (`allergen_checker.db`), `unittest` (14 tests), Docker, Railway (`https://smart-allergen-checker-production.up.railway.app`)

## Slide 5: System Design — System Architecture Diagram
- **4 Layers:** Presentation (React 3D Hero + Scanner Workspace) → API Gateway (`api.py` with food-label validation gate) → CV & NLP Engine (`src/`) → SQLite Data Layer (`data/allergen_checker.db`).

## Slide 6: System Design — Flowchart / Workflow Diagram
- `Start` → `Upload Image / Barcode` → `OpenCV Preprocess + Parallel OCR` → `Food Label & Confidence >= 60%?`
  - **No:** Error (non-food) or `UNABLE_TO_VERIFY` (manual text editor)
  - **Yes:** `Semantic Zoning + Rule/Fuzzy/ML + Expiry` → `SQLite Audit + Evidence Overlay + PDF` → `End`

## Slide 7: System Design — ER Diagram
- `allergen_categories` (`category_key` PK) `1:N` `allergen_synonyms` (`id` PK, `category_key` FK)
- `user_profiles` (`profile_name` PK)
- `scan_history` (`id` PK, `verdict`, `ocr_avg_conf`, `quality_score`, `expiry_date`, `evidence_image_b64`)

## Slide 8: Implementation — Main Interface & Modules
- 3D Interactive Hero Landing (`SafeEATS` — `ALLERGEN CHECK`) + Scanner Workspace with upload, camera, and 33-allergen profile presets.

## Slide 9: Implementation — Key Functionalities
- Color-coded OCR bounding-box overlay (Red = allergen, Amber = precautionary, Blue = expiry), `UNABLE_TO_VERIFY` manual editor, and non-food image rejection.

## Slide 10: Implementation — Outputs & Results
- **14/14** automated `unittest` cases pass in `9.48s`; live `/api/scan` completes in **~3.5s** on Railway; zero false positives on *cocoa butter* / *oat milk* traps.

## Slide 11: Conclusion — Summary & Future Scope
- **Summary:** Delivered a fast, transparent, local-first allergen checker deployed on Railway.
- **Future Scope:** Regional Indian-script OCR (Hindi, Kannada, Tamil), offline PWA mobile viewfinder guidance, and botanical cross-reactivity alerts.

## Slide 12: References (IEEE Format)
- [1] R. Smith, *"An Overview of the Tesseract OCR Engine,"* ICDAR, IEEE, 2007.
- [2] Y. Geifman & R. El-Yaniv, *"Selective Classification for Deep Neural Networks,"* NeurIPS, 2017.
- [3] G. Bradski, *"The OpenCV Library,"* Dr. Dobb's Journal, 2000.
- [4] FSSAI Labelling Regulations (2020), EU Reg. 1169/2011, US FDA FASTER Act (2021).
- [5] Open Food Facts & RapidFuzz Documentation, Accessed Dec 2026.
