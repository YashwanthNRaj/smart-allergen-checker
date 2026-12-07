"""
Multi-Tier Allergen Matching Engine with Compound Disambiguation, Negation Guard,
Safe Fuzzy OCR Repair, Precautionary Separation, and Inline Evidence Highlighting.
Seshadripuram Institute of Technology, Mysuru - AIML Miniproject (BCS586)
"""

import html
import json
import re
from pathlib import Path
from typing import Dict, List, Any, Optional, Set, Tuple
from rapidfuzz import fuzz

from src.chemical_formula import ChemicalFormulaRecognizer
from src.text_cleaner import LabelTextCleaner


class AllergenMatcher:
    """
    Deterministic, explainable rule-based allergen verification engine:
    - Tier 1: Semantic-Zone & Compound-Exclusion-Aware Exact Synonym Matching
    - Tier 2: Safe Vocabulary-Guarded Fuzzy Levenshtein + OCR-Confusion Repair
    - Tier 3: Custom User Keyword Matching
    - Tier 4: Precautionary Cross-Contamination Analysis + Claim Contradiction Checks
    """

    OCR_CHAR_FIXES = str.maketrans({"0": "o", "1": "l", "5": "s", "$": "s", "@": "a"})

    def __init__(
        self,
        taxonomy_path: Optional[str] = None,
        taxonomy_data: Optional[Dict[str, Any]] = None
    ):
        if taxonomy_data is not None:
            data = taxonomy_data
        else:
            if taxonomy_path is None:
                taxonomy_path = str(Path(__file__).parent.parent / "data" / "allergens_taxonomy.json")
            with open(taxonomy_path, "r", encoding="utf-8") as f:
                data = json.load(f)

        self.categories: Dict[str, Any] = data.get("categories", {})
        self.regional_categories: Dict[str, Any] = data.get("regional_categories", {})
        self.all_categories: Dict[str, Any] = {**self.regional_categories, **self.categories}
        self.compound_exclusions: Dict[str, List[str]] = data.get("compound_exclusions", {})
        self.precautionary_phrases: List[str] = data.get("precautionary_phrases", [])
        self.negation_phrases: List[str] = data.get("negation_phrases", [])
        self.safe_vocab: Set[str] = {w.lower() for w in data.get("safe_food_vocabulary", [])}

        # Build complete exact-synonym set across all categories so fuzzy matching never
        # mutates one legitimate allergen (e.g., 'mustard') into another (e.g., 'custard').
        self.all_exact_tokens: Set[str] = set(self.safe_vocab)
        for cat_info in self.all_categories.values():
            for syn in cat_info.get("synonyms", []):
                for part in re.split(r'[\s/\-\(\)]+', syn.lower()):
                    if len(part) >= 3:
                        self.all_exact_tokens.add(part)

    def reload_taxonomy(self, taxonomy_data: Dict[str, Any]) -> None:
        """Refresh matcher rules from SQLite/JSON without recreating instances."""
        self.__init__(taxonomy_data=taxonomy_data)

    def get_available_allergens(self, include_regional: bool = False) -> Dict[str, str]:
        """Return dict of {category_key: display_name}."""
        if include_regional:
            combined = {**self.categories, **self.regional_categories}
            return {k: v["name"] for k, v in combined.items()}
        return {k: v["name"] for k, v in self.categories.items()}

    @staticmethod
    def extract_context_sentence(text: str, matched_word: str, window: int = 65) -> str:
        """Extract surrounding text snippet for transparent evidence verification."""
        if not text:
            return matched_word
        pattern = re.compile(re.escape(matched_word), re.IGNORECASE)
        match = pattern.search(text)
        if not match:
            return matched_word

        start = max(0, match.start() - window)
        end = min(len(text), match.end() + window)
        snippet = text[start:end].strip()
        prefix = "..." if start > 0 else ""
        suffix = "..." if end < len(text) else ""
        return f"{prefix}{snippet}{suffix}"

    @staticmethod
    def _mask_terms(text_lower: str, terms: List[str]) -> str:
        """Replace excluded compound phrases with spaces of equal length to preserve indices."""
        masked = text_lower
        for phrase in sorted(terms, key=len, reverse=True):
            p = phrase.lower().strip()
            if not p:
                continue
            pattern = rf'\b{re.escape(p)}\b'
            masked = re.sub(pattern, lambda m: " " * len(m.group(0)), masked)
        return masked

    @staticmethod
    def _mask_negated_claims(text_lower: str) -> str:
        """
        Mask explicit negation statements in general text (e.g. 'gluten-free',
        'dairy free', 'free from milk and soy', 'does not contain peanuts').
        """
        masked = text_lower
        # Hyphen/space '-free' constructs: e.g. 'gluten-free', 'peanut free'
        masked = re.sub(r'\b[a-z]+[\-\s]+free\b', lambda m: " " * len(m.group(0)), masked)
        # 'free from ...' / 'does not contain ...' up to sentence boundary
        masked = re.sub(
            r'\b(?:free\s+from|free\s+of|does\s+not\s+contain|without|no\s+added)\s+[^.;]+',
            lambda m: " " * len(m.group(0)),
            masked
        )
        return masked

    @classmethod
    def _ocr_normalize_token(cls, token: str) -> str:
        """Apply conservative OCR character-shape normalization for fuzzy checks."""
        return token.translate(cls.OCR_CHAR_FIXES)

    def _find_category_exact_matches(
        self,
        scan_text: str,
        raw_reference_text: str,
        cat_key: str,
        cat_info: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Find all non-overlapping exact synonym matches for a category, longest-first.
        """
        exclusions = self.compound_exclusions.get(cat_key, [])
        masked_text = self._mask_terms(scan_text.lower(), exclusions)

        synonyms = sorted(
            {s.strip() for s in cat_info.get("synonyms", []) if s.strip()},
            key=len,
            reverse=True
        )

        occupied_spans: List[Tuple[int, int]] = []
        found: List[Dict[str, Any]] = []

        for syn in synonyms:
            syn_lower = syn.lower()
            pattern = re.compile(rf'(?<![a-z0-9]){re.escape(syn_lower)}(?![a-z0-9])')
            for m in pattern.finditer(masked_text):
                span = (m.start(), m.end())
                # Skip if contained within an already-matched longer synonym (e.g. 'milk' inside 'skimmed milk powder')
                if any(s <= span[0] and span[1] <= e for s, e in occupied_spans):
                    continue
                occupied_spans.append(span)
                matched_exact_slice = scan_text[span[0]:span[1]].strip() or syn
                found.append({
                    "category_key": cat_key,
                    "category_name": cat_info["name"],
                    "matched_term": matched_exact_slice,
                    "canonical_synonym": syn,
                    "match_type": "Exact Synonym",
                    "confidence_score": 100.0,
                    "evidence_context": self.extract_context_sentence(raw_reference_text, matched_exact_slice),
                    "severity": cat_info.get("severity_default", "High"),
                    "clinical_note": cat_info.get("risk_note", "")
                })
                break  # Record each distinct synonym once per product scan

        return found

    def analyze(
        self,
        extracted_text: str,
        active_allergen_keys: List[str],
        custom_keywords: Optional[List[str]] = None,
        enable_fuzzy: bool = True,
        fuzzy_threshold: float = 84.0,
        ocr_uncertain: bool = False,
        uncertain_reasons: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Run full semantic-zone-aware allergen verification pipeline on extracted text.
        """
        if not extracted_text or not extracted_text.strip():
            return {
                "verdict": "UNABLE_TO_VERIFY",
                "status_color": "warning",
                "summary": "No readable text extracted from label.",
                "matches": [],
                "precautionary": [],
                "contradictions": [],
                "flagged_words": [],
                "precautionary_words": [],
                "chemical_formulas": [],
                "zones": LabelTextCleaner.segment_zones(""),
                "uncertainty_reasons": uncertain_reasons or ["OCR extracted zero readable characters."],
                "partial_uncertainty_warning": True
            }

        zones = LabelTextCleaner.segment_zones(extracted_text)
        cleaned = zones["cleaned_text"]

        # Direct ingredient text combines explicit Ingredients + Contains + unsegmented remainder
        # (with free-from / negation phrases masked in remainder).
        direct_parts = []
        if zones["ingredients_text"]:
            direct_parts.append(zones["ingredients_text"])
        if zones["contains_text"]:
            direct_parts.append(zones["contains_text"])
        if zones["remainder_text"]:
            direct_parts.append(self._mask_negated_claims(zones["remainder_text"].lower()))

        direct_scan_text = " . ".join(p for p in direct_parts if p.strip())
        if not direct_scan_text.strip() and not zones["precautionary_text"] and not zones["free_from_text"]:
            direct_scan_text = self._mask_negated_claims(cleaned.lower())

        matches: List[Dict[str, Any]] = []
        flagged_words: Set[str] = set()
        matched_categories: Set[str] = set()
        chemical_formulas = ChemicalFormulaRecognizer.extract(direct_scan_text)

        # -----------------------------------------------------------------
        # TIER 1: Exact Synonym Matching (Direct Ingredients / Contains)
        # -----------------------------------------------------------------
        for cat_key in active_allergen_keys:
            cat_info = self.all_categories.get(cat_key)
            if not cat_info or not direct_scan_text.strip():
                continue

            cat_matches = self._find_category_exact_matches(
                scan_text=direct_scan_text,
                raw_reference_text=cleaned,
                cat_key=cat_key,
                cat_info=cat_info
            )
            for item in cat_matches:
                matches.append(item)
                flagged_words.add(item["matched_term"].lower())
                matched_categories.add(cat_key)

        # -----------------------------------------------------------------
        # TIER 1B: Formula aliases (only for unambiguous label chemicals)
        # -----------------------------------------------------------------
        # A molecular formula normally cannot prove its food source.  The small
        # mapping in ChemicalFormulaRecognizer therefore includes only specific
        # food-label additives such as sodium metabisulfite -> sulfites.
        for formula in chemical_formulas:
            cat_key = formula.get("allergen_key")
            if not cat_key or cat_key not in active_allergen_keys or cat_key in matched_categories:
                continue
            cat_info = self.all_categories.get(cat_key)
            if not cat_info:
                continue
            canonical_formula = str(formula.get("formula") or formula.get("raw_formula") or "")
            if not canonical_formula:
                continue
            matches.append({
                "category_key": cat_key,
                "category_name": cat_info["name"],
                "matched_term": canonical_formula,
                "canonical_synonym": canonical_formula,
                "match_type": "Chemical Formula Alias",
                "confidence_score": 100.0,
                "evidence_context": self.extract_context_sentence(cleaned, str(formula.get("raw_formula") or canonical_formula)),
                "severity": cat_info.get("severity_default", "High"),
                "clinical_note": (
                    f"Formula {formula.get('display_formula', canonical_formula)} maps to "
                    f"{formula.get('name', 'a documented food-label additive')}."
                )
            })
            flagged_words.add(canonical_formula.lower())
            matched_categories.add(cat_key)

        # -----------------------------------------------------------------
        # TIER 2: Safe Context-Aware Fuzzy OCR Repair
        # -----------------------------------------------------------------
        if enable_fuzzy and direct_scan_text.strip():
            # Mask all category exclusions globally before tokenizing for fuzzy checks
            fuzzy_source = direct_scan_text.lower()
            for excl_list in self.compound_exclusions.values():
                fuzzy_source = self._mask_terms(fuzzy_source, excl_list)

            raw_tokens = re.findall(r"[a-z0-9\-']+", fuzzy_source)
            candidate_tokens = [
                tok.strip("-'")
                for tok in raw_tokens
                if len(tok.strip("-'")) >= 3 and tok.strip("-'") not in self.all_exact_tokens
            ]

            for tok in dict.fromkeys(candidate_tokens):
                # Skip tokens that look purely numeric
                if not any(c.isalpha() for c in tok):
                    continue

                norm_tok = self._ocr_normalize_token(tok)
                best_score = 0.0
                best_hit: Optional[Tuple[str, Dict[str, Any], str]] = None

                for cat_key in active_allergen_keys:
                    if cat_key in matched_categories:
                        continue
                    cat_info = self.all_categories.get(cat_key)
                    if not cat_info:
                        continue

                    for syn in cat_info.get("synonyms", []):
                        syn_lower = syn.lower().strip()
                        # Allow exact OCR digit-swap repair (e.g. s0y -> soy) for 3+ char single words,
                        # and general fuzzy Levenshtein repair for 5+ char words.
                        if " " in syn_lower or len(syn_lower) < 3:
                            continue

                        if norm_tok == syn_lower and norm_tok != tok:
                            score = 98.0
                        else:
                            if len(syn_lower) < 5 or len(tok) < 5:
                                continue
                            # Guard against false positives on medium-length words
                            if abs(len(tok) - len(syn_lower)) > 2:
                                continue
                            score = max(fuzz.ratio(syn_lower, tok), fuzz.ratio(syn_lower, norm_tok))

                        req_threshold = max(fuzzy_threshold, 86.0 if len(syn_lower) <= 6 else fuzzy_threshold)
                        if req_threshold <= score < 100.0 and score > best_score:
                            best_score = score
                            best_hit = (cat_key, cat_info, syn)

                if best_hit is not None:
                    cat_key, cat_info, syn = best_hit
                    matched_categories.add(cat_key)
                    flagged_words.add(tok)
                    matches.append({
                        "category_key": cat_key,
                        "category_name": cat_info["name"],
                        "matched_term": f"{tok} ≈ {syn}",
                        "canonical_synonym": syn,
                        "match_type": f"Fuzzy OCR Repair ({best_score:.0f}%)",
                        "confidence_score": round(best_score, 1),
                        "evidence_context": self.extract_context_sentence(cleaned, tok),
                        "severity": cat_info.get("severity_default", "High"),
                        "clinical_note": f"Possible OCR character distortion of '{syn}'. {cat_info.get('risk_note', '')}"
                    })

        # -----------------------------------------------------------------
        # TIER 3: Custom User Keywords
        # -----------------------------------------------------------------
        if custom_keywords and direct_scan_text.strip():
            for kw in custom_keywords:
                kw_clean = kw.strip().lower()
                if not kw_clean:
                    continue
                pattern = rf'(?<![a-z0-9]){re.escape(kw_clean)}(?![a-z0-9])'
                if re.search(pattern, direct_scan_text.lower()):
                    flagged_words.add(kw_clean)
                    matches.append({
                        "category_key": "custom",
                        "category_name": f"Custom Keyword: {kw.strip()}",
                        "matched_term": kw.strip(),
                        "canonical_synonym": kw.strip(),
                        "match_type": "User Custom Keyword",
                        "confidence_score": 100.0,
                        "evidence_context": self.extract_context_sentence(cleaned, kw.strip()),
                        "severity": "User Defined",
                        "clinical_note": "Matched against user-specified custom ingredient keyword."
                    })

        # -----------------------------------------------------------------
        # TIER 4: Precautionary / Cross-Contamination Analysis
        # -----------------------------------------------------------------
        precautionary_alerts: List[Dict[str, Any]] = []
        precautionary_words: Set[str] = set()
        prec_zone = zones["precautionary_text"]

        if prec_zone:
            # Split individual precautionary clauses
            for clause in re.split(r'(?<!\d)\.(?!\d)', prec_zone):
                c_clean = clause.strip()
                if not c_clean:
                    continue
                c_lower = c_clean.lower()
                matched_prec_cats: List[str] = []
                matched_prec_keys: List[str] = []
                matched_prec_terms: List[str] = []

                for cat_key in active_allergen_keys:
                    cat_info = self.all_categories.get(cat_key)
                    if not cat_info:
                        continue
                    hits = self._find_category_exact_matches(c_clean, c_clean, cat_key, cat_info)
                    if hits:
                        matched_prec_cats.append(cat_info["name"])
                        matched_prec_keys.append(cat_key)
                        for h in hits:
                            matched_prec_terms.append(h["matched_term"])
                            precautionary_words.add(h["matched_term"].lower())
                    elif enable_fuzzy:
                        # OCR-normalized / fuzzy check inside precautionary clauses (e.g., '5oy' -> 'soy', 'tree nllts' -> 'tree nuts')
                        exclusions = self.compound_exclusions.get(cat_key, [])
                        c_masked = self._mask_terms(c_lower, exclusions)
                        c_toks = [t.strip("-'") for t in re.findall(r"[a-z0-9\-']+", c_masked) if len(t.strip("-'")) >= 3]
                        matched_fuzzy_prec = None
                        for tok in c_toks:
                            if not any(ch.isalpha() for ch in tok):
                                continue
                            norm_tok = self._ocr_normalize_token(tok)
                            for syn in cat_info.get("synonyms", []):
                                syn_l = syn.lower().strip()
                                if len(syn_l) < 3:
                                    continue
                                if " " not in syn_l and norm_tok == syn_l and norm_tok != tok:
                                    matched_fuzzy_prec = tok
                                    break
                                if len(syn_l) >= 5 and len(tok) >= 5 and tok not in self.all_exact_tokens and abs(len(tok) - len(syn_l)) <= 2:
                                    if max(fuzz.ratio(syn_l, tok), fuzz.ratio(syn_l, norm_tok)) >= max(fuzzy_threshold, 86.0):
                                        matched_fuzzy_prec = tok
                                        break
                            if matched_fuzzy_prec:
                                break
                        # Multi-word precautionary fuzzy check (e.g. 'tree nllts' -> 'tree nuts')
                        if not matched_fuzzy_prec:
                            for syn in cat_info.get("synonyms", []):
                                syn_l = syn.lower().strip()
                                if " " not in syn_l or len(syn_l) < 7:
                                    continue
                                n_words = len(syn_l.split())
                                for i in range(max(0, len(c_toks) - n_words + 1)):
                                    cand_phrase = " ".join(c_toks[i:i + n_words])
                                    if abs(len(cand_phrase) - len(syn_l)) <= 2 and fuzz.ratio(syn_l, cand_phrase) >= 84.0:
                                        matched_fuzzy_prec = cand_phrase
                                        break
                                if matched_fuzzy_prec:
                                    break
                        if matched_fuzzy_prec:
                            matched_prec_cats.append(cat_info["name"])
                            matched_prec_keys.append(cat_key)
                            matched_prec_terms.append(matched_fuzzy_prec)
                            precautionary_words.add(matched_fuzzy_prec.lower())

                # Also check custom keywords in precautionary text
                for kw in (custom_keywords or []):
                    kw_c = kw.strip().lower()
                    if kw_c and re.search(rf'\b{re.escape(kw_c)}\b', c_lower):
                        matched_prec_cats.append(f"Custom: {kw.strip()}")
                        matched_prec_keys.append("custom")
                        matched_prec_terms.append(kw.strip())
                        precautionary_words.add(kw_c)

                precautionary_alerts.append({
                    "phrase": c_clean,
                    "evidence_context": c_clean,
                    "affects_profile": bool(matched_prec_cats),
                    "affected_categories": matched_prec_cats,
                    "affected_category_keys": list(dict.fromkeys(matched_prec_keys)),
                    "matched_terms": matched_prec_terms,
                    "note": (
                        f"Cross-contamination advisory mentioning selected profile: {', '.join(matched_prec_cats)}."
                        if matched_prec_cats
                        else "General facility cross-contamination advisory statement present."
                    )
                })

        # -----------------------------------------------------------------
        # Claim Contradiction Detection (e.g. 'Dairy-Free' + Casein)
        # -----------------------------------------------------------------
        contradictions: List[str] = []
        free_from_lower = zones["free_from_text"].lower()
        if free_from_lower and matches:
            for m in matches:
                cat_key = m["category_key"]
                if cat_key == "milk" and re.search(r'\b(?:dairy|milk)[\-\s]*free\b', free_from_lower):
                    contradictions.append(f"Label mentions 'dairy/milk-free' yet '{m['matched_term']}' appears in ingredients.")
                elif cat_key == "wheat_gluten" and re.search(r'\b(?:wheat|gluten)[\-\s]*free\b', free_from_lower):
                    contradictions.append(f"Label mentions 'gluten/wheat-free' yet '{m['matched_term']}' appears in ingredients.")
                elif cat_key == "peanuts" and re.search(r'\bpeanut[\-\s]*free\b', free_from_lower):
                    contradictions.append(f"Label mentions 'peanut-free' yet '{m['matched_term']}' appears in ingredients.")

        # -----------------------------------------------------------------
        # Final Verdict (Strictly aligned with Phase 1 Slide 6 & Safety Ethics)
        # -----------------------------------------------------------------
        # Put profile-affecting advisories first so they are immediately visible
        precautionary_alerts.sort(key=lambda item: (not item["affects_profile"], item["phrase"]))
        profile_prec_alerts = [p for p in precautionary_alerts if p["affects_profile"]]

        if matches:
            verdict = "POTENTIAL_ALLERGEN_DETECTED"
            status_color = "danger"
            unique_cats = list(dict.fromkeys(m["category_name"] for m in matches))
            summary = f"Potential allergen detected: matched {', '.join(unique_cats)} in extracted ingredient text."
        elif ocr_uncertain:
            verdict = "UNABLE_TO_VERIFY"
            status_color = "warning"
            summary = "Unable to verify reliably due to low image readability or uncertain OCR output. Manual label check required."
        elif profile_prec_alerts:
            verdict = "CROSS_CONTAMINATION_RISK"
            status_color = "warning"
            affected = sorted({c for p in profile_prec_alerts for c in p["affected_categories"]})
            summary = f"No direct match in ingredients, but precautionary advisory mentions: {', '.join(affected)}."
        elif precautionary_alerts:
            verdict = "CROSS_CONTAMINATION_RISK"
            status_color = "warning"
            summary = "No direct match in ingredients, but manufacturer precautionary/facility statement is present."
        else:
            verdict = "NO_MATCH_IN_EXTRACTED_TEXT"
            status_color = "success"
            summary = "No match found in extracted text for your selected allergens. Verify the physical label before consumption."

        return {
            "verdict": verdict,
            "status_color": status_color,
            "summary": summary,
            "matches": matches,
            "precautionary": precautionary_alerts,
            "contradictions": contradictions,
            "flagged_words": sorted(flagged_words),
            "precautionary_words": sorted(precautionary_words),
            "chemical_formulas": chemical_formulas,
            "zones": zones,
            "uncertainty_reasons": (uncertain_reasons or []) if ocr_uncertain else [],
            "partial_uncertainty_warning": bool(ocr_uncertain)
        }

    @staticmethod
    def render_highlighted_html(
        extracted_text: str,
        flagged_words: List[str],
        precautionary_words: Optional[List[str]] = None,
        low_conf_words: Optional[List[str]] = None
    ) -> str:
        """
        Produce clean, XSS-safe inline HTML highlighting matched allergens (red),
        precautionary mentions (amber), and uncertain OCR tokens (dashed amber underline).
        """
        if not extracted_text:
            return "<span style='color:#64748b;'>No extracted text available.</span>"

        # Collect non-overlapping spans with priority: direct > precautionary > low_conf
        spans: List[Tuple[int, int, str]] = []

        def mark_terms(terms: List[str], kind: str) -> None:
            for term in sorted({t for t in terms if t and "≈" not in t}, key=len, reverse=True):
                pat = re.compile(rf'(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])', re.IGNORECASE)
                for m in pat.finditer(extracted_text):
                    s, e = m.start(), m.end()
                    if any(not (e <= os or s >= oe) for os, oe, _ in spans):
                        continue
                    spans.append((s, e, kind))

        # Include fuzzy source tokens (the left side of 'tok ≈ syn')
        expanded_flagged = []
        for w in flagged_words:
            expanded_flagged.append(w.split("≈")[0].strip() if "≈" in w else w)

        mark_terms(expanded_flagged, "direct")
        mark_terms(precautionary_words or [], "precautionary")
        mark_terms(low_conf_words or [], "low_conf")

        spans.sort(key=lambda x: x[0])

        chunks: List[str] = []
        cursor = 0
        for s, e, kind in spans:
            if s > cursor:
                chunks.append(html.escape(extracted_text[cursor:s]))
            token_html = html.escape(extracted_text[s:e])
            if kind == "direct":
                chunks.append(
                    f'<mark style="background:#fee2e2;color:#991b1b;border:1px solid #fca5a5;'
                    f'padding:1px 5px;border-radius:4px;font-weight:700;">{token_html}</mark>'
                )
            elif kind == "precautionary":
                chunks.append(
                    f'<mark style="background:#fef3c7;color:#92400e;border:1px solid #fcd34d;'
                    f'padding:1px 5px;border-radius:4px;font-weight:600;">{token_html}</mark>'
                )
            else:
                chunks.append(
                    f'<span title="Low OCR confidence - verify manually" '
                    f'style="border-bottom:2px dashed #d97706;background:#fffbeb;padding:0 2px;">{token_html}</span>'
                )
            cursor = e

        if cursor < len(extracted_text):
            chunks.append(html.escape(extracted_text[cursor:]))

        return "".join(chunks)
