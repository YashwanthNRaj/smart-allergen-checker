"""
SQLite Persistence Layer for Allergen Taxonomy, Profiles, and Scan Audit History
Seshadripuram Institute of Technology, Mysuru - AIML Miniproject (BCS586)
Addresses Phase 1 Slide 8: "JSON file for allergen list and synonyms (SQLite if the list grows)"
"""

import hashlib
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional


class AllergenDatabase:
    """
    Lightweight SQLite storage seeded from allergens_taxonomy.json.
    Supports custom synonyms, saved user allergy profiles, and scan audit history.
    """

    DEFAULT_PROFILES = {
        "Big 5 Common (Milk, Peanut, Tree Nut, Egg, Soy)": {
            "allergens": ["milk", "peanuts", "tree_nuts", "eggs", "soy"],
            "custom_keywords": []
        },
        "US FDA Big 9": {
            "allergens": ["milk", "eggs", "fish", "crustaceans", "tree_nuts", "peanuts", "wheat_gluten", "soy", "sesame"],
            "custom_keywords": []
        },
        "EU 14 / FSSAI Standard": {
            "allergens": [
                "milk", "peanuts", "tree_nuts", "eggs", "soy", "wheat_gluten",
                "fish", "crustaceans", "molluscs", "sesame", "mustard",
                "celery", "lupin", "sulfites"
            ],
            "custom_keywords": []
        },
        "Japan 28 Regulated": {
            "allergens": [
                "wheat_gluten", "milk", "eggs", "peanuts", "buckwheat", "crustaceans",
                "tree_nuts", "apple", "banana", "beef", "chicken", "gelatin",
                "kiwi", "matsutake", "orange", "peach", "pork", "fish", "soy",
                "molluscs", "sesame", "yam"
            ],
            "custom_keywords": []
        },
        "South Korea 22": {
            "allergens": [
                "eggs", "milk", "buckwheat", "peanuts", "soy", "wheat_gluten",
                "pine_nut", "tree_nuts", "crustaceans", "molluscs", "pork",
                "peach", "tomato", "sulfites", "chicken", "beef", "fish"
            ],
            "custom_keywords": []
        },
        "All 33 Worldwide Allergens": {
            "allergens": [
                "peanuts", "milk", "wheat_gluten", "soy", "crustaceans", "eggs",
                "tree_nuts", "fish", "molluscs", "sesame", "mustard", "celery",
                "lupin", "sulfites", "buckwheat", "pine_nut", "coconut", "kiwi",
                "mango", "peach", "apple", "orange", "banana", "tomato", "yam",
                "matsutake", "pork", "beef", "chicken", "gelatin", "legumes",
                "corn", "carmine"
            ],
            "custom_keywords": []
        }
    }

    def __init__(
        self,
        db_path: Optional[str] = None,
        taxonomy_path: Optional[str] = None
    ):
        root = Path(__file__).parent.parent
        self.db_path = Path(db_path) if db_path else root / "data" / "allergen_checker.db"
        self.taxonomy_path = Path(taxonomy_path) if taxonomy_path else root / "data" / "allergens_taxonomy.json"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self.sync_from_json()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS allergen_categories (
                    category_key TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    severity_default TEXT NOT NULL,
                    description TEXT,
                    common_sources_json TEXT,
                    risk_note TEXT
                );

                CREATE TABLE IF NOT EXISTS allergen_synonyms (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    category_key TEXT NOT NULL,
                    synonym TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'standard',
                    UNIQUE(category_key, synonym),
                    FOREIGN KEY(category_key) REFERENCES allergen_categories(category_key)
                );

                CREATE TABLE IF NOT EXISTS user_profiles (
                    profile_name TEXT PRIMARY KEY,
                    allergens_json TEXT NOT NULL,
                    custom_keywords_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS scan_history (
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
                    expiry_status TEXT,
                    summary TEXT,
                    profile_name TEXT,
                    active_allergens_json TEXT NOT NULL DEFAULT '[]',
                    custom_keywords_json TEXT NOT NULL DEFAULT '[]',
                    fuzzy_threshold REAL,
                    matches_json TEXT NOT NULL DEFAULT '[]',
                    precautionary_json TEXT NOT NULL DEFAULT '[]',
                    contradictions_json TEXT NOT NULL DEFAULT '[]',
                    uncertainty_reasons_json TEXT NOT NULL DEFAULT '[]',
                    chemical_formulas_json TEXT NOT NULL DEFAULT '[]',
                    extracted_text TEXT,
                    cleaned_text TEXT,
                    zones_json TEXT NOT NULL DEFAULT '{}',
                    ocr_stats_json TEXT NOT NULL DEFAULT '{}',
                    quality_stats_json TEXT NOT NULL DEFAULT '{}',
                    date_stats_json TEXT NOT NULL DEFAULT '{}',
                    ml_probs_json TEXT NOT NULL DEFAULT '{}',
                    evidence_image_b64 TEXT,
                    highlighted_html TEXT,
                    token_boxes_json TEXT NOT NULL DEFAULT '[]',
                    image_width INTEGER,
                    image_height INTEGER,
                    original_image_b64 TEXT
                );
            """)
            self._ensure_scan_history_columns(conn)

    def _ensure_scan_history_columns(self, conn: sqlite3.Connection) -> None:
        """Migrate older scan_history tables in-place to support detailed audit columns."""
        existing = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(scan_history)").fetchall()
        }
        migrations = [
            ("summary", "TEXT"),
            ("profile_name", "TEXT"),
            ("active_allergens_json", "TEXT NOT NULL DEFAULT '[]'"),
            ("custom_keywords_json", "TEXT NOT NULL DEFAULT '[]'"),
            ("fuzzy_threshold", "REAL"),
            ("matches_json", "TEXT NOT NULL DEFAULT '[]'"),
            ("precautionary_json", "TEXT NOT NULL DEFAULT '[]'"),
            ("contradictions_json", "TEXT NOT NULL DEFAULT '[]'"),
            ("uncertainty_reasons_json", "TEXT NOT NULL DEFAULT '[]'"),
            ("chemical_formulas_json", "TEXT NOT NULL DEFAULT '[]'"),
            ("extracted_text", "TEXT"),
            ("cleaned_text", "TEXT"),
            ("zones_json", "TEXT NOT NULL DEFAULT '{}'"),
            ("ocr_stats_json", "TEXT NOT NULL DEFAULT '{}'"),
            ("quality_stats_json", "TEXT NOT NULL DEFAULT '{}'"),
            ("date_stats_json", "TEXT NOT NULL DEFAULT '{}'"),
            ("ml_probs_json", "TEXT NOT NULL DEFAULT '{}'"),
            ("evidence_image_b64", "TEXT"),
            ("highlighted_html", "TEXT"),
            ("token_boxes_json", "TEXT NOT NULL DEFAULT '[]'"),
            ("image_width", "INTEGER"),
            ("image_height", "INTEGER"),
            ("original_image_b64", "TEXT"),
        ]
        for col_name, col_def in migrations:
            if col_name not in existing:
                conn.execute(f"ALTER TABLE scan_history ADD COLUMN {col_name} {col_def}")

    def sync_from_json(self, force: bool = False) -> None:
        """Seed or refresh standard categories/synonyms from allergens_taxonomy.json."""
        if not self.taxonomy_path.exists():
            return

        raw_bytes = self.taxonomy_path.read_bytes()
        taxonomy = json.loads(raw_bytes.decode("utf-8"))

        json_version = taxonomy.get("version", "1.0.0")
        json_sig = f"{json_version}:{hashlib.sha256(raw_bytes).hexdigest()[:12]}"
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM metadata WHERE key = 'taxonomy_version'").fetchone()
            current_version = row["value"] if row else None

            if not force and current_version == json_sig:
                return

            categories = {**taxonomy.get("categories", {}), **taxonomy.get("regional_categories", {})}
            for cat_key, info in categories.items():
                conn.execute("""
                    INSERT INTO allergen_categories
                        (category_key, name, severity_default, description, common_sources_json, risk_note)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(category_key) DO UPDATE SET
                        name = excluded.name,
                        severity_default = excluded.severity_default,
                        description = excluded.description,
                        common_sources_json = excluded.common_sources_json,
                        risk_note = excluded.risk_note
                """, (
                    cat_key,
                    info.get("name", cat_key),
                    info.get("severity_default", "High"),
                    info.get("description", ""),
                    json.dumps(info.get("common_sources", [])),
                    info.get("risk_note", "")
                ))

                conn.execute(
                    "DELETE FROM allergen_synonyms WHERE category_key = ? AND source = 'standard'",
                    (cat_key,)
                )
                for syn in info.get("synonyms", []):
                    conn.execute(
                        "INSERT OR IGNORE INTO allergen_synonyms (category_key, synonym, source) VALUES (?, ?, 'standard')",
                        (cat_key, syn.strip())
                    )

            for name, profile in self.DEFAULT_PROFILES.items():
                conn.execute("""
                    INSERT OR IGNORE INTO user_profiles (profile_name, allergens_json, custom_keywords_json, updated_at)
                    VALUES (?, ?, ?, ?)
                """, (
                    name,
                    json.dumps(profile["allergens"]),
                    json.dumps(profile["custom_keywords"]),
                    datetime.now().isoformat(timespec="seconds")
                ))

            conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES ('taxonomy_version', ?)",
                (json_sig,)
            )

    def get_taxonomy(self) -> Dict[str, Any]:
        """Return merged taxonomy dictionary (JSON rules + SQLite synonyms including custom entries)."""
        base: Dict[str, Any] = {}
        if self.taxonomy_path.exists():
            with open(self.taxonomy_path, "r", encoding="utf-8") as f:
                base = json.load(f)

        regional_keys = set(base.get("regional_categories", {}).keys())
        categories: Dict[str, Any] = {}
        regional_categories: Dict[str, Any] = {}
        with self._connect() as conn:
            cat_rows = conn.execute("SELECT * FROM allergen_categories ORDER BY rowid").fetchall()
            for r in cat_rows:
                syn_rows = conn.execute(
                    "SELECT synonym FROM allergen_synonyms WHERE category_key = ? ORDER BY id",
                    (r["category_key"],)
                ).fetchall()
                entry = {
                    "name": r["name"],
                    "severity_default": r["severity_default"],
                    "description": r["description"],
                    "common_sources": json.loads(r["common_sources_json"] or "[]"),
                    "synonyms": [sr["synonym"] for sr in syn_rows],
                    "risk_note": r["risk_note"]
                }
                if r["category_key"] in regional_keys:
                    regional_categories[r["category_key"]] = entry
                else:
                    categories[r["category_key"]] = entry

        base["categories"] = categories
        base["regional_categories"] = regional_categories
        return base

    def add_custom_synonym(self, category_key: str, synonym: str) -> bool:
        """Add a user-defined synonym to SQLite under an existing allergen category."""
        clean = synonym.strip().lower()
        if not clean:
            return False
        with self._connect() as conn:
            exists = conn.execute(
                "SELECT 1 FROM allergen_categories WHERE category_key = ?", (category_key,)
            ).fetchone()
            if not exists:
                return False
            conn.execute(
                "INSERT OR IGNORE INTO allergen_synonyms (category_key, synonym, source) VALUES (?, ?, 'custom')",
                (category_key, clean)
            )
            return True

    def search_synonyms(self, query: str) -> List[Dict[str, str]]:
        """Search synonyms across all categories in SQLite."""
        q = f"%{query.strip().lower()}%"
        with self._connect() as conn:
            rows = conn.execute("""
                SELECT s.category_key, c.name AS category_name, s.synonym, s.source, c.severity_default
                FROM allergen_synonyms s
                JOIN allergen_categories c ON s.category_key = c.category_key
                WHERE LOWER(s.synonym) LIKE ? OR LOWER(c.name) LIKE ?
                ORDER BY c.name, s.synonym
            """, (q, q)).fetchall()
        return [dict(r) for r in rows]

    def get_synonym_counts(self) -> Dict[str, int]:
        """Return count of synonyms per allergen category."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT category_key, COUNT(*) AS cnt FROM allergen_synonyms GROUP BY category_key"
            ).fetchall()
        return {r["category_key"]: int(r["cnt"]) for r in rows}

    def list_profiles(self) -> Dict[str, Dict[str, List[str]]]:
        """Return all saved user allergy profiles."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM user_profiles ORDER BY rowid").fetchall()
        return {
            r["profile_name"]: {
                "allergens": json.loads(r["allergens_json"]),
                "custom_keywords": json.loads(r["custom_keywords_json"])
            }
            for r in rows
        }

    def save_profile(self, profile_name: str, allergens: List[str], custom_keywords: List[str]) -> bool:
        """Save or update a named allergy profile."""
        clean_name = profile_name.strip()
        if not clean_name:
            return False
        with self._connect() as conn:
            conn.execute("""
                INSERT INTO user_profiles (profile_name, allergens_json, custom_keywords_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(profile_name) DO UPDATE SET
                    allergens_json = excluded.allergens_json,
                    custom_keywords_json = excluded.custom_keywords_json,
                    updated_at = excluded.updated_at
            """, (
                clean_name,
                json.dumps(allergens),
                json.dumps(custom_keywords),
                datetime.now().isoformat(timespec="seconds")
            ))
        return True

    @staticmethod
    def _safe_json_loads(raw: Optional[str], default: Any) -> Any:
        if not raw:
            return default
        try:
            return json.loads(raw)
        except Exception:
            return default

    def _row_to_detailed_record(self, r: sqlite3.Row, include_image: bool = False) -> Dict[str, Any]:
        matched_categories = self._safe_json_loads(r["matched_categories_json"], [])
        matched_terms = self._safe_json_loads(r["matched_terms_json"], [])
        matches = self._safe_json_loads(r["matches_json"], [])
        precautionary = self._safe_json_loads(r["precautionary_json"], [])
        contradictions = self._safe_json_loads(r["contradictions_json"], [])
        uncertainty_reasons = self._safe_json_loads(r["uncertainty_reasons_json"], [])
        chemical_formulas = self._safe_json_loads(r["chemical_formulas_json"], [])
        active_allergens = self._safe_json_loads(r["active_allergens_json"], [])
        custom_keywords = self._safe_json_loads(r["custom_keywords_json"], [])
        zones = self._safe_json_loads(r["zones_json"], {})
        ocr_stats = self._safe_json_loads(r["ocr_stats_json"], {})
        quality_stats = self._safe_json_loads(r["quality_stats_json"], {})
        date_stats = self._safe_json_loads(r["date_stats_json"], {})
        ml_probs = self._safe_json_loads(r["ml_probs_json"], {})
        token_boxes = self._safe_json_loads(r["token_boxes_json"], [])

        # Deduplicate while preserving order for summary pills
        unique_categories = list(dict.fromkeys(matched_categories))
        unique_terms = list(dict.fromkeys(matched_terms))
        extracted_text = r["extracted_text"] or ""
        cleaned_text = r["cleaned_text"] or ""
        evidence_img = r["evidence_image_b64"]
        original_img = r["original_image_b64"]

        record: Dict[str, Any] = {
            "id": r["id"],
            "scanned_at": r["scanned_at"],
            "source_type": r["source_type"],
            "product_name": r["product_name"],
            "engine_mode": r["engine_mode"],
            "verdict": r["verdict"],
            "summary": r["summary"] or "",
            "profile_name": r["profile_name"] or "",
            "active_allergens": active_allergens,
            "custom_keywords": custom_keywords,
            "fuzzy_threshold": r["fuzzy_threshold"],
            "matched_categories": unique_categories,
            "matched_terms": unique_terms,
            "matches": matches,
            "precautionary": precautionary,
            "precautionary_count": r["precautionary_count"],
            "contradictions": contradictions,
            "uncertainty_reasons": uncertainty_reasons,
            "chemical_formulas": chemical_formulas,
            "extracted_text": extracted_text,
            "cleaned_text": cleaned_text,
            "highlighted_html": r["highlighted_html"] or "",
            "zones": zones,
            "token_boxes": token_boxes,
            "image_width": r["image_width"],
            "image_height": r["image_height"],
            "ocr_avg_conf": r["ocr_avg_conf"],
            "quality_score": r["quality_score"],
            "expiry_date": r["expiry_date"],
            "expiry_status": r["expiry_status"],
            "ocr_stats": ocr_stats,
            "quality_stats": quality_stats,
            "date_stats": date_stats,
            "ml_probs": ml_probs,
            "has_image": bool(original_img or evidence_img),
            "is_detailed": bool(extracted_text or matches or active_allergens or ocr_stats),
            # Legacy keys for compatibility
            "ID": r["id"],
            "Timestamp": r["scanned_at"],
            "Source": r["source_type"],
            "Product / Label": r["product_name"],
            "Engine": r["engine_mode"],
            "Verdict": r["verdict"],
            "OCR Conf (%)": r["ocr_avg_conf"] if r["ocr_avg_conf"] is not None else "-",
        }
        if include_image:
            record["evidence_image"] = evidence_img or ""
            record["original_image"] = original_img or ""
        return record

    def log_scan(
        self,
        source_type: str,
        product_name: str,
        engine_mode: str,
        verdict: str,
        matched_categories: List[str],
        matched_terms: List[str],
        precautionary_count: int = 0,
        ocr_avg_conf: Optional[float] = None,
        quality_score: Optional[int] = None,
        expiry_date: Optional[str] = None,
        expiry_status: Optional[str] = None,
        summary: Optional[str] = None,
        profile_name: Optional[str] = None,
        active_allergens: Optional[List[str]] = None,
        custom_keywords: Optional[List[str]] = None,
        fuzzy_threshold: Optional[float] = None,
        matches: Optional[List[Dict[str, Any]]] = None,
        precautionary: Optional[List[Dict[str, Any]]] = None,
        contradictions: Optional[List[str]] = None,
        uncertainty_reasons: Optional[List[str]] = None,
        chemical_formulas: Optional[List[Dict[str, Any]]] = None,
        extracted_text: Optional[str] = None,
        cleaned_text: Optional[str] = None,
        zones: Optional[Dict[str, Any]] = None,
        ocr_stats: Optional[Dict[str, Any]] = None,
        quality_stats: Optional[Dict[str, Any]] = None,
        date_stats: Optional[Dict[str, Any]] = None,
        ml_probs: Optional[Dict[str, float]] = None,
        evidence_image_b64: Optional[str] = None,
        highlighted_html: Optional[str] = None,
        token_boxes: Optional[List[Dict[str, Any]]] = None,
        image_width: Optional[int] = None,
        image_height: Optional[int] = None,
        original_image_b64: Optional[str] = None,
    ) -> int:
        """Persist a detailed scan audit entry in SQLite."""
        with self._connect() as conn:
            cur = conn.execute("""
                INSERT INTO scan_history (
                    scanned_at, source_type, product_name, engine_mode, verdict,
                    matched_categories_json, matched_terms_json, precautionary_count,
                    ocr_avg_conf, quality_score, expiry_date, expiry_status,
                    summary, profile_name, active_allergens_json, custom_keywords_json,
                    fuzzy_threshold, matches_json, precautionary_json, contradictions_json,
                    uncertainty_reasons_json, chemical_formulas_json, extracted_text,
                    cleaned_text, zones_json, ocr_stats_json, quality_stats_json,
                    date_stats_json, ml_probs_json, evidence_image_b64,
                    highlighted_html, token_boxes_json, image_width, image_height, original_image_b64
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                source_type,
                product_name,
                engine_mode,
                verdict,
                json.dumps(matched_categories),
                json.dumps(matched_terms),
                precautionary_count,
                ocr_avg_conf,
                quality_score,
                expiry_date,
                expiry_status,
                summary or "",
                profile_name or "",
                json.dumps(active_allergens or []),
                json.dumps(custom_keywords or []),
                fuzzy_threshold,
                json.dumps(matches or []),
                json.dumps(precautionary or []),
                json.dumps(contradictions or []),
                json.dumps(uncertainty_reasons or []),
                json.dumps(chemical_formulas or []),
                extracted_text or "",
                cleaned_text or "",
                json.dumps(zones or {}),
                json.dumps(ocr_stats or {}),
                json.dumps(quality_stats or {}),
                json.dumps(date_stats or {}),
                json.dumps(ml_probs or {}),
                evidence_image_b64 or "",
                highlighted_html or "",
                json.dumps(token_boxes or []),
                image_width,
                image_height,
                original_image_b64 or "",
            ))
            return int(cur.lastrowid)

    def get_scan_history(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Retrieve recent scan audit records (flat tabular summary for CSV/DataFrame)."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM scan_history ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        records = []
        for r in rows:
            cats = list(dict.fromkeys(self._safe_json_loads(r["matched_categories_json"], [])))
            terms = list(dict.fromkeys(self._safe_json_loads(r["matched_terms_json"], [])))
            contradictions = self._safe_json_loads(r["contradictions_json"], [])
            formulas = self._safe_json_loads(r["chemical_formulas_json"], [])
            extracted = (r["extracted_text"] or "").strip()
            preview = (extracted[:120] + "...") if len(extracted) > 120 else extracted
            records.append({
                "ID": r["id"],
                "Timestamp": r["scanned_at"],
                "Source": r["source_type"],
                "Product / Label": r["product_name"],
                "Profile": r["profile_name"] or "-",
                "Engine": r["engine_mode"],
                "Verdict": r["verdict"],
                "Matched Categories": ", ".join(cats),
                "Matched Terms": ", ".join(terms),
                "Precautionary": r["precautionary_count"],
                "Contradictions": len(contradictions),
                "Chemical Formulas": len(formulas),
                "OCR Conf (%)": r["ocr_avg_conf"] if r["ocr_avg_conf"] is not None else "-",
                "Quality Score": r["quality_score"] if r["quality_score"] is not None else "-",
                "Expiry": r["expiry_date"] or "Not Found",
                "Shelf Status": r["expiry_status"] or "-",
                "Extracted Text Preview": preview or "-",
            })
        return records

    def get_scan_history_detailed(self, limit: int = 200, include_images: bool = False) -> List[Dict[str, Any]]:
        """Retrieve detailed structured scan history records."""
        cols = "*" if include_images else """
            id, scanned_at, source_type, product_name, engine_mode, verdict,
            matched_categories_json, matched_terms_json, precautionary_count,
            ocr_avg_conf, quality_score, expiry_date, expiry_status,
            summary, profile_name, active_allergens_json, custom_keywords_json,
            fuzzy_threshold, matches_json, precautionary_json, contradictions_json,
            uncertainty_reasons_json, chemical_formulas_json, extracted_text,
            cleaned_text, zones_json, ocr_stats_json, quality_stats_json,
            date_stats_json, ml_probs_json,
            highlighted_html, token_boxes_json, image_width, image_height,
            CASE WHEN evidence_image_b64 IS NOT NULL AND evidence_image_b64 != '' THEN '1' ELSE '' END AS evidence_image_b64,
            CASE WHEN original_image_b64 IS NOT NULL AND original_image_b64 != '' THEN '1' ELSE '' END AS original_image_b64
        """
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {cols} FROM scan_history ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._row_to_detailed_record(r, include_image=include_images) for r in rows]

    def get_scan_record(self, scan_id: int) -> Optional[Dict[str, Any]]:
        """Retrieve a single full audit record including its stored evidence thumbnail."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM scan_history WHERE id = ?", (scan_id,)
            ).fetchone()
        if not row:
            return None
        return self._row_to_detailed_record(row, include_image=True)

    def delete_scan_record(self, scan_id: int) -> bool:
        """Delete a single scan audit record by ID."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM scan_history WHERE id = ?", (scan_id,))
            return cur.rowcount > 0

    def clear_scan_history(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM scan_history")
