<div align="center">

# VISVESVARAYA TECHNOLOGICAL UNIVERSITY
**“JNANA SANGAMA”, BELAGAVI, KARNATAKA – 590018**

*(Insert VTU Logo Here)*

### A Mini Project Report on
# “SMART PRODUCT LABEL AND ALLERGEN CHECKER (VERILABEL)”

*Submitted in partial fulfillment of the requirement for the award of the degree of*  
**Bachelor of Engineering in Artificial Intelligence and Machine Learning**  
*(Course Code: BCS586)*

**Submitted By**

| Name | USN |
| :--- | :--- |
| **Benaka Raj B** | `4PQ24AI004` |
| **Yashwanth N Raj** | `4PQ24AI031` |
| **Hayavadana S Hayagreev** | `4PQ24AI011` |

**Under the Guidance of**  
**Prof. Amitha S**  
Assistant Professor, Department of AI & ML  
Seshadripuram Institute of Technology, Kadakola, Mysuru

*(Insert SIT Kadakola Logo Here)*

**2026 – 2027**  
**DEPARTMENT OF ARTIFICIAL INTELLIGENCE AND MACHINE LEARNING**  
**SESHADRIPURAM INSTITUTE OF TECHNOLOGY**  
Plot No. 4, 5, 6B & 7A, Kadakola Industrial Area, Kadakola Village, Mysuru – 571311, Karnataka, India

</div>

---

<div align="center">

## DEPARTMENT OF ARTIFICIAL INTELLIGENCE AND MACHINE LEARNING
### SESHADRIPURAM INSTITUTE OF TECHNOLOGY, KADAKOLA, MYSURU – 571311

*(Insert SIT Kadakola Logo Here)*

# CERTIFICATE

</div>

Certified that the mini project work entitled **“SMART PRODUCT LABEL AND ALLERGEN CHECKER (VERILABEL)”** carried out by **Benaka Raj B (`4PQ24AI004`)**, **Yashwanth N Raj (`4PQ24AI031`)**, and **Hayavadana S Hayagreev (`4PQ24AI011`)**, bonafide students of **Seshadripuram Institute of Technology, Kadakola**, in partial fulfillment for the award of **Bachelor of Engineering in Artificial Intelligence & Machine Learning** of the **Visvesvaraya Technological University, Belagavi** during the academic year **2026–2027**. It is certified that all corrections/suggestions indicated for Internal Assessment have been incorporated in the Report deposited in the departmental library.

The project report has been approved as it satisfies the academic requirements in respect of Mini Project work (`BCS586`) prescribed for the said Degree.

| Signature of the Guide | Signature of the HOD | Signature of the Principal |
| :--- | :--- | :--- |
| **Prof. Amitha S** | **Dr. Chandru A S** | **Dr. K Rama Narasimha** |
| Assistant Professor | Professor & Head | Principal |
| Dept. of AIML, SIT Kadakola | Dept. of AIML, SIT Kadakola | SIT Kadakola |

---

## ACKNOWLEDGEMENT

Wholeheartedly, we thank our **SET Management** for providing the necessary environment, infrastructure, and encouragement for carrying out our mini project work at **Seshadripuram Institute of Technology, Kadakola, Mysuru**.

We would like to express our sincere thanks to our beloved Principal **Dr. K Rama Narasimha** for giving us moral support and continuous encouragement, which has been the key to the successful completion of the mini project.

We are pleased to acknowledge **Dr. Chandru A S**, Head of the Department, Department of Artificial Intelligence and Machine Learning, for his encouragement and support throughout the project.

We express our deep sense of gratitude to our project guide **Prof. Amitha S**, Assistant Professor, Department of Artificial Intelligence and Machine Learning, for her constant guidance, technical insights, and constructive feedback throughout every stage of this work.

We also express our heart-felt gratitude to our Mini Project Co-ordinator **Prof. Madhu B**, Assistant Professor, Department of Artificial Intelligence and Machine Learning, for her valuable suggestions and excellent coordination rendered throughout this project.

Further, we extend our thanks to all the faculty members and technical staff of our department for their suggestions, support, and assistance in providing resources at needed times.

Finally, we express our sincere gratitude to our parents and friends who have been the embodiment of love and affection, which helped us carry out the project smoothly and successfully.

- **Benaka Raj B** (`4PQ24AI004`)
- **Yashwanth N Raj** (`4PQ24AI031`)
- **Hayavadana S Hayagreev** (`4PQ24AI011`)

---

## ABSTRACT

Food allergies affect millions of consumers worldwide, yet packaged food ingredient labels frequently print text in small fonts, suffer from curved or glossy wrappers, and conceal allergens behind chemical, regional, or INS/E-number synonyms (such as *sodium caseinate* or *ghee* for milk, *ovalbumin* for egg, *arachis* or *moongphali* for peanut, *maida* for wheat, and *INS 220* for sulfites). Furthermore, automated Optical Character Recognition (OCR) introduces safety risks when blurry, skewed, or torn labels produce misread text.

This project presents **VeriLabel (Smart Product Label and Allergen Checker)**, a local-first, explainable computer vision and NLP pipeline that detects allergens, precautionary warnings, claim contradictions, and expiry dates from packaged food labels. The system integrates an adaptive OpenCV preprocessing pipeline (canonical resolution scaling, Tenengrad/Laplacian blur detection, P98–P02 contrast analysis, bilateral denoising, CLAHE enhancement, projection-profile deskewing, adaptive thresholding, and dark-wrapper polarity inversion) with multi-pass Tesseract OCR and token-level bounding-box evidence overlays. Extracted text is normalized for chemical formulae, repaired for hyphenated line breaks, segmented into semantic zones (`Ingredients`, `Contains`, `May Contain`, and `Free-From`), and evaluated by a precision rule and RapidFuzz fuzzy-matching engine covering **33 worldwide allergen categories** (with India FSSAI, USA FDA, EU 14, Japan 28, and South Korea 22 presets) alongside a classical TF-IDF + Logistic Regression baseline.

Crucially, the system enforces a **calibrated uncertainty gate (`Unable to Verify`)** that refuses to guess on degraded or cropped labels and provides an interactive manual verification editor. Persistent SQLite storage (`allergen_checker.db`) maintains allergen taxonomies, user allergy profiles, and detailed scan audit history, complemented by EAN-13 barcode lookup (Open Food Facts), downloadable ReportLab PDF audit reports, a 3D interactive React/Three.js web workspace (`api.py` + `frontend/`), and cloud deployment on Railway.

> **Safety Notice:** VeriLabel is a decision-support tool that highlights matched ingredient evidence and flags uncertain OCR reads; it does not provide medical advice or guarantee product safety.

---

## LIST OF CONTENTS

| Sl. No. | Section | Index | Page No. |
| :---: | :---: | :--- | :---: |
| **1** | | **INTRODUCTION** | **1–5** |
| | 1.1 | Overview | 1 |
| | 1.2 | Problem Statement | 2 |
| | 1.3 | The Solution | 2 |
| | 1.4 | Scope | 3 |
| | 1.5 | Existing System | 3 |
| | 1.6 | Proposed System | 4 |
| | 1.7 | Organization of the Project Report | 5 |
| **2** | | **LITERATURE SURVEY** | **6–7** |
| | 2.1 | Reviewed Papers | 6 |
| | 2.2 | Survey Findings | 7 |
| **3** | | **SYSTEM REQUIREMENT AND SPECIFICATION** | **8–11** |
| | 3.1 | Stakeholders | 8 |
| | 3.2 | Functional Requirements | 8 |
| | 3.3 | Non-Functional Requirements | 9 |
| | 3.4 | System Requirements | 9 |
| | 3.5 | Requirements Traceability Matrix (RTM) | 10–11 |
| **4** | | **SYSTEM ANALYSIS AND DESIGN** | **12–16** |
| | 4.1 | System Analysis | 12 |
| | 4.2 | High Level Design | 12–15 |
| | | 4.2.1 System Architecture | 12 |
| | | 4.2.2 DB Design (DFD Level 0 & Level 1) | 13 |
| | | 4.2.3 DB Table Structure & ER Diagram | 14–15 |
| | 4.3 | Low Level Design (UML Class Diagram) | 15–16 |
| | 4.4 | User Interface Design | 16 |
| **5** | | **IMPLEMENTATION** | **17–19** |
| | 5.1 | Methodology & Techniques | 17 |
| | 5.2 | Control Flow | 17–18 |
| | 5.3 | Pseudo Code | 19 |
| **6** | | **TESTING** | **20–22** |
| | 6.1 | Design of Test Cases | 20 |
| | 6.2 | Test Cases & Benchmark Results | 21–22 |
| **7** | | **SNAPSHOTS AND RESULT DISCUSSION** | **23–26** |
| **8** | | **FUTURE ENHANCEMENT** | **27** |
| **9** | | **CONCLUSION** | **28** |
| **10** | | **REFERENCES** | **29** |
| **11** | | **APPENDIX** | **30** |

---

## LIST OF FIGURES

| Figure No. | Title | Page No. |
| :---: | :--- | :---: |
| Fig. 3.2 | Use Case Diagram — VeriLabel Allergen Checker | 8 |
| Fig. 4.2.1 | High-Level 7-Stage System Architecture | 12 |
| Fig. 4.2.2a | Data Flow Diagram (DFD Level 0) | 13 |
| Fig. 4.2.2b | Data Flow Diagram (DFD Level 1) | 13 |
| Fig. 4.2.3 | Entity-Relationship (ER) Diagram | 15 |
| Fig. 4.3 | UML Class Diagram | 16 |
| Fig. 5.2 | End-to-End Control Flow Diagram | 18 |

## LIST OF TABLES

| Table No. | Table Title | Page No. |
| :---: | :--- | :---: |
| Table 3.4 | Hardware and Software System Requirements | 9 |
| Table 3.5 | Requirements Traceability Matrix (RTM) | 10–11 |
| Table 4.2.3 | SQLite Database Table Structure (`scan_history` & Taxonomy) | 14 |
| Table 6.2 | Functional, Safety-Gate, and Boundary Test Cases | 21–22 |

---

## Chapter 1: INTRODUCTION

### 1.1 Overview
Food allergies and intolerances represent a critical public health challenge, where accidental exposure to trace ingredients such as peanuts, tree nuts, milk, eggs, soy, wheat gluten, sesame, or sulfites can trigger severe anaphylactic reactions. While packaged food regulations such as India’s FSSAI, the US FDA (FALCPA/FASTER), and EU Regulation 1169/2011 mandate ingredient disclosure, real-world food labels remain difficult for consumers to parse quickly and reliably.

Ingredient lists are often printed in tiny, low-contrast typography across curved or dark metallic wrappers and frequently use chemical, regional, or additive synonyms—for example, *sodium caseinate*, *whey*, or *ghee* for milk; *ovalbumin* for egg; *arachis* or *moongphali* for peanut; *maida* for wheat; and *INS 220* for sulfites. At the same time, naive OCR apps pose a dangerous failure mode: if an image is blurry, shadowed, or torn, a silent misread can cause an unsafe product to appear safe.

**VeriLabel (Smart Product Label and Allergen Checker)** addresses these challenges through a transparent, deterministic, and locally executable 7-stage pipeline combining OpenCV image restoration, multi-pass Tesseract OCR, semantic clause zoning, compound-aware rule and fuzzy allergen matching, a classical ML baseline, calibrated uncertainty gating (`Unable to Verify`), SQLite audit persistence, EAN-13 barcode lookup, and downloadable PDF audit reports.

### 1.2 Problem Statement
Consumers with food allergies, parents, and caregivers struggle to verify packaged food safety reliably due to:
1. **Hidden & Regional Synonyms:** Allergens appear under scientific, culinary, or INS/E-number names (*casein*, *lecithin*, *kaju*, *maida*, *INS 220*) rather than plain English labels.
2. **Adverse Packaging & Capture Conditions:** Skewed camera angles, uneven lighting shadows, dark-background wrappers, and motion blur degrade standard OCR accuracy.
3. **False-Positive Traps:** Naive keyword search flags safe ingredients such as *cocoa butter* (not dairy), *oat milk* (not dairy), *coconut* vs. *tree nuts* depending on profile, or *gluten-free* claims.
4. **Silent OCR Failures:** Existing scanners rarely refuse to guess on unreadable or torn labels, creating false-negative safety hazards.
5. **Lack of Auditability:** Users lack a unified tool that overlays visual bounding-box evidence, checks shelf-life expiry dates, and archives verifiable scan reports.

### 1.3 The Solution
- **Adaptive OpenCV Preprocessing (`src/preprocessor.py`):** Automatically assesses image blur (Tenengrad/Laplacian), contrast (P98–P02), and polarity, then applies bilateral denoising, CLAHE contrast enhancement, projection-profile deskewing, adaptive thresholding, and inversion for dark wrappers.
- **Multi-Pass Tesseract OCR (`src/ocr_engine.py`):** Evaluates candidate preprocessed images, scores token-level confidence, and draws color-coded bounding boxes (red = direct allergen, amber = precautionary, blue = free-from/metadata).
- **Semantic Zoning & Disambiguation (`src/text_cleaner.py`, `src/allergen_matcher.py`):** Repairs hyphenated line breaks, separates `Ingredients`, `Contains`, `May Contain`, and `Free-From` clauses, applies compound exclusion guards, detects claim contradictions (e.g., *"Dairy-Free"* alongside *whey*), and recovers minor OCR typos via RapidFuzz.
- **Calibrated Uncertainty Gate:** Flags low-confidence, blurry, or truncated labels as `UNABLE_TO_VERIFY` and opens an editable manual-verification workflow.
- **Full-Stack Web Platform & Persistence:** Exposes all capabilities through a Starlette + Uvicorn REST API (`api.py`), a React + Three.js 3D web interface (`frontend/`), a Streamlit dashboard (`app.py`), SQLite audit history (`src/database.py`), Open Food Facts barcode lookup (`src/barcode_service.py`), and ReportLab PDF export (`src/report_generator.py`).

### 1.4 Scope
- **In Scope:** Image upload and camera-captured packaged food labels; 33 worldwide allergen categories with 5 regulatory presets (India FSSAI, USA FDA, EU 14, Japan 28, South Korea 22) plus custom keywords; chemical formula normalization; expiry date detection; EAN-13 barcode decoding and Open Food Facts lookup; SQLite scan history & custom synonym management; PDF audit report generation; and automated 12-image benchmark evaluation.
- **Out of Scope:** Medical diagnosis, laboratory trace-contamination testing, or guaranteed allergen-free certification.

### 1.5 Existing System
Current approaches rely on manual reading of small ingredient prints or basic cloud/mobile barcode scanners:
- **Manual Inspection:** Time-consuming, error-prone for unfamiliar chemical/INS names, and difficult under poor lighting or visual strain.
- **Basic Barcode-Only Apps:** Fail when local/regional products are missing from cloud databases or when packaging formulations change without barcode updates.
- **Naive OCR Tools:** Lack domain-specific preprocessing for dark/skewed wrappers, lack precautionary vs. direct-ingredient zoning, and produce false positives (*cocoa butter*, *oat milk*) or silent false negatives on blurry photos.

### 1.6 Proposed System
VeriLabel provides an end-to-end, privacy-preserving software system that:
1. Executes 100% locally using open-source OpenCV, Tesseract OCR, RapidFuzz, and scikit-learn-style classical TF-IDF + Logistic Regression—requiring zero paid API keys.
2. Evaluates image quality before trusting OCR output and refuses to guess when quality is insufficient.
3. Distinguishes direct allergens from precautionary (`May contain`) warnings and detects label claim contradictions.
4. Persists complete scan audits, evidence thumbnails, user allergy profiles, and custom synonyms in SQLite (`data/allergen_checker.db`).
5. Serves both desktop and mobile browsers via a responsive React + Three.js web app deployed on Railway.

### 1.7 Organization of the Project Report
- **Chapter 1** introduces the background, problem statement, proposed solution, and scope.
- **Chapter 2** reviews relevant literature on food label OCR, allergen NLP, and uncertainty-aware pipelines.
- **Chapter 3** details stakeholders, functional/non-functional requirements, system specifications, and the Requirements Traceability Matrix (RTM).
- **Chapter 4** presents system analysis, high-level architecture, DFD Level 0/1, SQLite schema, ER diagram, UML Class diagram, and UI design.
- **Chapter 5** covers implementation methodology, control flow, and core algorithm pseudocode.
- **Chapter 6** describes unit, integration, safety-gate, and boundary test cases alongside benchmark results.
- **Chapter 7** discusses live system snapshots and evaluation findings, followed by **Future Enhancement**, **Conclusion**, **References**, and **Appendix**.

---

## Chapter 2: LITERATURE SURVEY

### 2.1 Reviewed Papers
1. **Tesseract OCR & Document Image Binarization Techniques (Smith, IEEE / Open-Source Literature):** Demonstrates that multi-pass LSTM-based OCR accuracy drops sharply under skew, uneven illumination, and low contrast unless preceded by adaptive thresholding, morphological cleaning, and projection-profile deskewing. This directly motivates `LabelPreprocessor` in `src/preprocessor.py`.
2. **Food Allergen Labeling & Consumer Safety Studies (FSSAI / EFSA / FDA Reviews):** Highlights that hidden nomenclature (*caseinate*, *ovalbumin*, *arachis*, *INS 220*) and ambiguous precautionary allergen labeling (`May contain traces of...`) are primary causes of accidental allergen ingestion, motivating our 33-category synonym taxonomy and semantic zone segmentation (`src/text_cleaner.py`).
3. **Fuzzy String Matching for Noisy OCR Post-Correction (RapidFuzz / Levenshtein Literature):** Shows that bounded edit-distance matching with token-length guards recovers common OCR character substitutions (`0`/`O`, `1`/`l`, `rn`/`m`) without introducing false positives on short words, informing `AllergenMatcher` (`src/allergen_matcher.py`).
4. **Uncertainty Quantification & Selective Prediction in Safety-Critical ML (Geifman & El-Yaniv):** Establishes that abstaining (`Unable to Verify`) on low-confidence or out-of-distribution inputs is essential when false negatives carry high real-world risk, guiding our calibrated quality and OCR confidence gate.
5. **Open Food Facts Crowdsourced Product Database:** Provides an open, global EAN-13/UPC product and ingredient API used as a complementary lookup path in `src/barcode_service.py` alongside visual label OCR.

### 2.2 Survey Findings
The literature and domain survey confirmed three core design requirements: (1) OCR alone is insufficient without image-quality gating and wrapper-specific preprocessing; (2) rule-based semantic zoning combined with compound disambiguation outperforms pure black-box classification for explainability; and (3) users require clear visual evidence (highlighted text and bounding boxes) rather than opaque pass/fail labels.

---

## Chapter 3: SYSTEM REQUIREMENT AND SPECIFICATION

### 3.1 Stakeholders
- **Allergic Consumers & Caregivers:** Primary end-users scanning packaged food labels and barcodes to check against personal allergy profiles.
- **Nutritionists & Food Safety Reviewers:** Users auditing ingredient lists, precautionary warnings, claim contradictions, and PDF audit reports.
- **Developers & AIML Project Team:** Responsible for designing, benchmarking, testing, and maintaining the CV/NLP pipeline and web platform.
- **Academic Evaluators:** Faculty guides and examiners evaluating the BCS586 mini-project architecture, test coverage, and benchmark metrics.

### 3.2 Functional Requirements
- **FR-1 (Profile & Taxonomy Management):** Users must be able to select from 5 regulatory allergen presets or custom allergen categories and add custom keywords/synonyms persisted in SQLite.
- **FR-2 (Image Preprocessing & Quality Gate):** The system must compute blur, contrast, and skew metrics, apply adaptive OpenCV restoration, and flag severely degraded images.
- **FR-3 (Multi-Pass OCR & Evidence Overlay):** The system must extract text and token bounding boxes via Tesseract OCR and render color-coded evidence overlays.
- **FR-4 (Semantic Zoning & Allergen Matching):** The system must separate `Ingredients`, `Contains`, `May Contain`, and `Free-From` clauses, apply compound exclusions, detect claim contradictions, and support RapidFuzz OCR repair.
- **FR-5 (Uncertainty Gate & Manual Re-Verification):** Low-confidence or partial reads must trigger `UNABLE_TO_VERIFY` and allow manual text editing and re-verification (`/api/reverify`).
- **FR-6 (Barcode, Expiry & PDF Audit Export):** The system must decode/lookup EAN-13 barcodes, parse expiry dates, store scan history in SQLite, and generate downloadable PDF audit reports.

### 3.3 Non-Functional Requirements
- **Usability:** Responsive dark-mode React + 3D web interface accessible on both desktop and mobile browsers.
- **Reliability & Safety:** Non-blocking `asyncio.to_thread` execution prevents long OCR/benchmark tasks from freezing concurrent requests; uncertainty gate prevents silent false negatives.
- **Explainability:** Every verdict includes matched terms, clause type, confidence score, and visual bounding-box highlights.
- **Portability:** Containerized via multi-stage `Dockerfile` (`python:3.11-slim` + `tesseract-ocr` + `node:20-slim` frontend build) for reproducible local or Railway cloud execution.

### 3.4 System Requirements

| Hardware Requirements | Software Requirements |
| :--- | :--- |
| Processor: Dual-core CPU or higher (x86_64 / Apple Silicon) | OS: macOS, Linux (Ubuntu/Debian), or Windows |
| RAM: Minimum 4 GB (8 GB recommended) | Python 3.11+ & Node.js 20+ (for frontend build) |
| Storage: Minimum 2 GB free disk space | Tesseract OCR (`tesseract-ocr`), SQLite 3 |
| Camera / Image Files (PNG, JPG, WEBP) | Python Libraries: `starlette`, `uvicorn`, `opencv-python-headless`, `pytesseract`, `rapidfuzz`, `reportlab`, `numpy`, `pandas`, `requests`, `streamlit` |

### 3.5 Requirements Traceability Matrix (RTM)

| Sl. No. | Req ID | Requirement | Description | Design ID | Test Case | Status | Remarks |
| :---: | :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| 1 | `REQ-01` | Image Preprocessing | Blur, contrast, deskew & dark-wrapper inversion | `D1-1` | `TC-01` | Pass | Verified in `test_preprocessor_quality_and_coordinates` |
| 2 | `REQ-02` | Semantic Text Cleaning | Hyphen repair & clause zoning (`May Contain`, `Free-From`) | `D2-1` | `TC-02` | Pass | Verified in `test_text_cleaner_hyphen_and_zones` |
| 3 | `REQ-03` | Compound Disambiguation | Exclude `cocoa butter`, `oat milk`, negation traps | `D3-1` | `TC-03` | Pass | Verified in `test_false_positive_traps_and_compound_exclusions` |
| 4 | `REQ-04` | Fuzzy OCR Recovery | Recover minor OCR typos via RapidFuzz | `D3-2` | `TC-04` | Pass | Verified in `test_fuzzy_ocr_typo_recovery` |
| 5 | `REQ-05` | Uncertainty & Contradiction Gate | Trigger `UNABLE_TO_VERIFY` & flag contradictory claims | `D4-1` | `TC-05` | Pass | Verified in `test_claim_contradiction_alert` & benchmark |
| 6 | `REQ-06` | Persistence, Barcode & PDF | SQLite history, EAN-13 lookup, ReportLab PDF export | `D5-1` | `TC-06` | Pass | Verified across 14 unit tests (`unittest`) |

---

## Chapter 4: SYSTEM ANALYSIS AND DESIGN

### 4.1 System Analysis
Analysis of real-world food packaging shows that single-pass OCR fails on dark wrappers, rotated labels, and uneven shadows, while naive keyword search fails on compound food names and precautionary clauses. Consequently, VeriLabel is designed as a modular 7-stage pipeline where each stage produces structured diagnostics (quality metrics, OCR confidence, zone segments, matched evidence, and ML baseline probabilities) that feed both the final verdict and the audit database.

### 4.2 High Level Design

#### 4.2.1 System Architecture
1. **Presentation Layer:** React 18 + TypeScript + Tailwind CSS + Three.js 3D Hero (`frontend/src/`) served as static assets from `frontend/dist`, plus optional Streamlit UI (`app.py`).
2. **Application / API Layer:** Starlette + Uvicorn (`api.py`) exposing `/api/scan`, `/api/reverify`, `/api/barcode/{code}`, `/api/barcode-decode`, `/api/benchmark`, `/api/history`, `/api/taxonomy/*`, and `/api/report-pdf`, with heavy CV/OCR/PDF tasks offloaded to `asyncio.to_thread`.
3. **Processing & Intelligence Layer (`src/`):** `LabelPreprocessor`, `OCREngine`, `ChemicalFormulaRecognizer`, `LabelTextCleaner`, `AllergenMatcher`, `ClassicalAllergenMLClassifier`, `ExpiryDetector`, `BarcodeService`, and `ReportGenerator`.
4. **Data Layer:** SQLite (`data/allergen_checker.db`) seeded from `data/allergens_taxonomy.json`.

#### 4.2.2 DB Design (Data Flow)
- **DFD Level 0:** User uploads Label Image / Barcode + Allergy Profile → **VeriLabel Engine** → Allergen Verdict + Visual Evidence + PDF Audit Report + History Record.
- **DFD Level 1:** Image Input → `1.0 Quality & OpenCV Preprocess` → `2.0 Multi-Pass Tesseract OCR` → `3.0 Semantic Cleaning & Zoning` → `4.0 Rule + Fuzzy + ML Matching & Uncertainty Gate` → `5.0 SQLite Audit Store & Report Output`.

#### 4.2.3 DB Table Structure (`data/allergen_checker.db`)

| Table Name | Key Columns | Data Types | Description |
| :--- | :--- | :--- | :--- |
| `allergen_categories` | `category_key` (PK), `name`, `severity_default`, `description`, `common_sources_json`, `risk_note` | `TEXT` | Stores 33 regulated & regional allergen categories |
| `allergen_synonyms` | `id` (PK), `category_key` (FK), `synonym`, `source` | `INTEGER`, `TEXT` | Stores standard, FSSAI, INS, and user-added synonyms |
| `user_profiles` | `profile_name` (PK), `allergens_json`, `custom_keywords_json`, `updated_at` | `TEXT` | Persists saved user/preset allergy profiles |
| `scan_history` | `id` (PK), `scanned_at`, `source_type`, `product_name`, `engine_mode`, `verdict`, `matched_categories_json`, `matched_terms_json`, `precautionary_count`, `ocr_avg_conf`, `quality_score`, `expiry_date`, `expiry_status`, `summary`, `profile_name`, `evidence_image_b64`, `highlighted_html`, `token_boxes_json` | `INTEGER`, `TEXT`, `REAL` | Stores full scan audit trail, OCR/quality stats, and evidence overlays |
| `metadata` | `key` (PK), `value` | `TEXT` | Tracks taxonomy schema version and sync state |

### 4.3 Low Level Design
The object-oriented design encapsulates image processing in `LabelPreprocessor`, OCR extraction and bounding-box annotation in `OCREngine`, text normalization in `LabelTextCleaner` and `ChemicalFormulaRecognizer`, rule/fuzzy matching in `AllergenMatcher`, classical TF-IDF + Logistic Regression scoring in `ClassicalAllergenMLClassifier`, persistence in `AllergenDatabase`, and PDF generation in `ReportGenerator`.

### 4.4 User Interface Design
The web interface (`frontend/`) features:
- **3D Interactive Hero Landing:** Three.js / React Three Fiber product packaging showcase with smooth transition into the scanner workspace.
- **Scanner Workspace:** Drag-and-drop image upload, 12 built-in challenging sample labels, EAN-13 barcode scanner/lookup, regulatory profile selector, and fuzzy threshold controls.
- **Evidence & Audit View:** Color-coded OCR bounding-box overlay, inline highlighted ingredient clauses, claim contradiction alerts, expiry status badge, manual re-verification editor, and 1-click PDF audit download.
- **History & Benchmark Views:** Searchable/exportable (JSON/CSV) SQLite scan history and live 12-image pipeline benchmark comparison.

---

## Chapter 5: IMPLEMENTATION

### 5.1 Methodology & Techniques
1. **Taxonomy Curation:** Built `data/allergens_taxonomy.json` covering 33 worldwide allergens, FSSAI/INS codes, and regional Indian synonyms.
2. **Adaptive Preprocessing:** Implemented canonical scaling, Tenengrad/Laplacian blur scoring, P98–P02 contrast analysis, bilateral denoising, CLAHE, projection-profile deskewing, and dark-wrapper inversion.
3. **Multi-Pass OCR:** Implemented candidate selection across `raw_gray`, `clahe`, `adaptive`, and `inverted` images with token confidence tracking.
4. **Semantic Zoning & Rule/Fuzzy Matching:** Implemented clause segmentation, compound exclusion rules, negation guards, chemical formula normalization, and RapidFuzz matching.
5. **Calibrated Uncertainty Gate:** Combined image viability, OCR safety confidence (`< 60.0`), and text-completeness checks to emit `UNABLE_TO_VERIFY` when unsafe to guess.
6. **Backend & Frontend Integration:** Built Starlette REST API (`api.py`) with `asyncio.to_thread` concurrency, React/Three.js frontend (`frontend/`), SQLite persistence, and ReportLab PDF export.
7. **Containerization & Cloud Deployment:** Packaged with multi-stage `Dockerfile` and deployed to Railway.

### 5.2 Control Flow
1. **Start / Initialize:** Load `AllergenDatabase`, `OCREngine`, `ClassicalAllergenMLClassifier`, and `AllergenMatcher`.
2. **Input Acquisition:** User uploads a label image, selects a preset sample, or enters/uploads an EAN-13 barcode.
3. **Quality & OCR (Image Path):** `LabelPreprocessor.prepare_ocr_bundle()` → `OCREngine.extract_best()` → evaluate `quality_stats["is_viable"]` and `safety_confidence`.
4. **Uncertainty Check:** If degraded/incomplete → return `UNABLE_TO_VERIFY` and prompt manual text verification; else proceed to matching.
5. **Matching & Risk Analysis:** `LabelTextCleaner` → `AllergenMatcher.analyze()` + `ExpiryDetector` + `ClassicalAllergenMLClassifier`.
6. **Audit & Output:** Save detailed record to `scan_history` in SQLite → render visual bounding-box overlay, highlighted HTML, and optional PDF audit report.

### 5.3 Pseudo Code
```text
START
  INPUT label_image, active_allergens, custom_keywords, fuzzy_threshold
  canonical_bgr, candidates, quality_stats <- LabelPreprocessor.prepare_ocr_bundle(label_image)
  ocr_res <- OCREngine.extract_best(candidates, quality_stats)

  IF NOT quality_stats.is_viable OR ocr_res.safety_confidence < 60.0 THEN
      SET verdict = "UNABLE_TO_VERIFY"
      PROMPT user_manual_verification(ocr_res.text)
  ELSE
      zones <- LabelTextCleaner.segment_zones(ocr_res.text)
      analysis <- AllergenMatcher.analyze(zones, active_allergens, custom_keywords, fuzzy_threshold)
      expiry <- ExpiryDetector.detect(ocr_res.text)
      ml_probs <- ClassicalAllergenMLClassifier.predict_proba(zones.cleaned_text)
      SAVE record TO SQLite.scan_history
      RETURN verdict, analysis, ocr_res.evidence_overlay, expiry, ml_probs
  END IF
END
```

---

## Chapter 6: TESTING

### 6.1 Design of Test Cases
The project is verified using `unittest` (`tests/test_pipeline.py` — 14 automated test cases) and the 12-image end-to-end benchmark (`src/evaluator.py`), covering:
- **Unit Testing:** Preprocessing metrics, text cleaning/zoning, chemical formula normalization, compound disambiguation, fuzzy OCR recovery, and expiry parsing.
- **Integration Testing:** Full image → OpenCV → Tesseract → Matcher → SQLite → ReportLab PDF pipeline.
- **Safety-Gate & Boundary Testing:** Severely blurred/noisy labels (`IMG-04`), torn/cropped labels (`IMG-10`), dark inverted wrappers (`IMG-06`), and tilted `-9.5°` / `-14°` labels (`IMG-07`, `IMG-11`).

### 6.2 Test Cases

| Test Case ID | Test Case Name | Description | Input Given | Expected Output | Actual Output | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| `TC-01` | Preprocessor Quality & Skew | Verify blur/contrast metrics & deskewing | Blurry & tilted `-9.5°` label images | Low blur score flagged; skew angle corrected | Flagged & deskewed accurately | **Pass** |
| `TC-02` | Text Cleaner & Zoning | Verify hyphen repair & clause splitting | `"milk pow-\nder. May contain soy."` | Direct: `milk powder`; Precautionary: `soy` | Zones segmented accurately | **Pass** |
| `TC-03` | Compound False-Positive Trap | Verify safe compounds are not flagged | `"cocoa butter, oat milk, almond"` (milk profile) | `NO_MATCH_IN_EXTRACTED_TEXT` for milk | No false-positive milk match | **Pass** |
| `TC-04` | Fuzzy OCR Recovery | Recover noisy OCR spelling errors | `"sodlum caselnate, peanuls"` | Matched `milk` & `peanuts` via RapidFuzz | Both allergens recovered | **Pass** |
| `TC-05` | Uncertainty & Contradiction Gate | Refuse guess on blurry label; flag contradictions | `4_degraded_blurry_label.png` & `"Dairy-free, contains whey"` | `UNABLE_TO_VERIFY` & contradiction alert | Gate & alert triggered | **Pass** |
| `TC-06` | SQLite, Barcode & PDF Export | Verify DB migration, EAN-13 roundtrip, PDF bytes | Sample EAN-13 + scan audit payload | Valid SQLite row & non-empty `%PDF` output | All 14 `unittest` cases `OK` | **Pass** |

---

## Chapter 7: SNAPSHOTS AND RESULT DISCUSSION

*(Insert live screenshots from `https://smart-allergen-checker-production.up.railway.app` here:)*
1. **Fig. 7.1:** VeriLabel 3D Interactive Hero Landing Page (`frontend/`).
2. **Fig. 7.2:** Scanner Workspace with Preset Label & Regulatory Profile Selection.
3. **Fig. 7.3:** Visual Evidence Overlay (Red/Amber/Blue Bounding Boxes) & Highlighted Ingredient Zones.
4. **Fig. 7.4:** `Unable to Verify` Safety Gate & Manual Text Re-Verification Editor.
5. **Fig. 7.5:** Scan Audit History & 12-Image Benchmark Evaluation Dashboard.

### Result Discussion
Across the 12-image evaluation benchmark (`src/evaluator.py`), adaptive OpenCV preprocessing combined with multi-pass Tesseract OCR and the semantic rule + RapidFuzz engine substantially outperforms raw single-pass OCR and the classical TF-IDF + Logistic Regression baseline. Specifically:
- Dark wrappers (`6_dark_chocolate_cocoa_butter.png`), tilted labels (`7_skewed_oat_milk_gluten_free.png`), and uneven-shadow labels (`9_uneven_shadow_egg_mustard.png`) are recovered cleanly via polarity inversion, projection-profile deskewing, and CLAHE.
- False-positive traps (*cocoa butter*, *oat milk*, *gluten-free* claims) are suppressed without sacrificing recall on hidden Indian/FSSAI synonyms (*maida*, *ghee*, *kaju*, *INS 220*).
- Degraded (`IMG-04`) and partial/torn (`IMG-10`) labels are safely routed to `UNABLE_TO_VERIFY`, preventing silent false negatives.

---

## Chapter 8: FUTURE ENHANCEMENT

1. **Multilingual & Regional Script OCR:** Add Tesseract language packs (`hin`, `kan`, `tam`) to scan regional Indian packaging directly.
2. **Native Mobile Camera App & Offline PWA:** Package as an installable Progressive Web App with real-time viewfinder quality guidance before capture.
3. **Lightweight Vision-Language Fallback:** Optional on-device vision-transformer OCR for severely curved cylindrical bottles.
4. **Personalized Cross-Reactivity Alerts:** Warn users about known botanical cross-reactivities (e.g., latex-fruit or birch-pollen syndromes).

---

## Chapter 9: CONCLUSION

**VeriLabel (Smart Product Label and Allergen Checker)** demonstrates a practical, safety-first application of computer vision and natural language processing to packaged food allergen verification. By combining adaptive OpenCV preprocessing, multi-pass Tesseract OCR, semantic clause zoning, compound-aware rule and fuzzy matching across 33 allergen categories, a calibrated `Unable to Verify` uncertainty gate, SQLite audit persistence, barcode lookup, and PDF reporting, the system delivers transparent, explainable, and verifiable allergen checks without relying on paid cloud APIs.

---

## Chapter 10: REFERENCES

1. R. Smith, *"An Overview of the Tesseract OCR Engine,"* Proceedings of the Ninth International Conference on Document Analysis and Recognition (ICDAR), IEEE, pp. 629–633, 2007.
2. G. Bradski, *"The OpenCV Library,"* Dr. Dobb's Journal of Software Tools, 2000.
3. Food Safety and Standards Authority of India (FSSAI), *Food Safety and Standards (Labelling and Display) Regulations*, 2020.
4. European Parliament, *Regulation (EU) No 1169/2011 on the Provision of Food Information to Consumers (Annex II Allergens)*, 2011.
5. U.S. Food and Drug Administration (FDA), *Food Allergen Labeling and Consumer Protection Act (FALCPA) & FASTER Act*, 2021.
6. M. Bachmann, *RapidFuzz: Rapid Fuzzy String Matching in Python*, GitHub / PyPI Documentation, 2024.
7. Y. Geifman and R. El-Yaniv, *"Selective Classification for Deep Neural Networks,"* Advances in Neural Information Processing Systems (NeurIPS), 2017.
8. Open Food Facts, *Open Collaborative Food Products Database & API*, https://world.openfoodfacts.org, 2026.

---

## Chapter 11: APPENDIX

### Project Repository & Live Deployment
- **GitHub Repository:** `https://github.com/YashwanthNRaj/smart-allergen-checker`
- **Live Web Application:** `https://smart-allergen-checker-production.up.railway.app`
- **Core Source Modules:**
  - `api.py` — Starlette + Uvicorn REST API & static frontend server
  - `src/preprocessor.py` — OpenCV image quality & restoration pipeline
  - `src/ocr_engine.py` — Multi-pass Tesseract OCR & bounding-box overlay
  - `src/text_cleaner.py` — Hyphen repair & semantic clause zoning
  - `src/allergen_matcher.py` — 33-category rule + RapidFuzz + disambiguation engine
  - `src/database.py` — SQLite taxonomy, profile, and audit history manager
  - `src/evaluator.py` — 12-image end-to-end benchmark & ablation suite
  - `tests/test_pipeline.py` — 14 automated unit & integration tests
