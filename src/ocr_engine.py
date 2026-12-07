"""
Multi-Pass Confidence-Weighted Tesseract OCR Engine & Evidence Visualizer
Seshadripuram Institute of Technology, Mysuru - AIML Miniproject (BCS586)
"""

from concurrent.futures import ThreadPoolExecutor
import os
import re
import cv2
import numpy as np
import pytesseract
from typing import Dict, List, Any, Optional

from src.chemical_formula import ChemicalFormulaRecognizer


class OCREngine:
    """
    Tesseract OCR wrapper featuring:
    - Multi-pass candidate evaluation (CLAHE, Adaptive Threshold, Inverted Polarity)
    - Word-level bounding boxes and confidence profiling
    - Calibrated Uncertainty Scoring ('Unable to Verify' safety gate)
    - Pixel-accurate visual evidence overlay (Red = Allergen, Amber = Low Conf, Blue = Expiry)
    """

    def __init__(self, tesseract_cmd: Optional[str] = None):
        if tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    @staticmethod
    def _run_tesseract_pass(image: np.ndarray, psm: int = 6) -> Dict[str, Any]:
        """Run a single pytesseract image_to_data pass and compute token reliability stats."""
        custom_config = f'--oem 3 --psm {psm}'
        data = pytesseract.image_to_data(
            image,
            config=custom_config,
            output_type=pytesseract.Output.DICT
        )

        n_boxes = len(data['text'])
        tokens: List[Dict[str, Any]] = []
        valid_confidences: List[float] = []
        full_text_parts: List[str] = []

        for i in range(n_boxes):
            word = str(data['text'][i]).strip()
            try:
                conf = float(data['conf'][i])
            except (TypeError, ValueError):
                conf = -1.0

            if not word or conf < 0:
                continue

            clean_word = re.sub(r'[^a-zA-Z0-9\-\(\)\[\]\{\},:+%;%\./₀-₉₊₋]', '', word)
            # Skip standalone punctuation noise (e.g., stray ')', ']', '.') with no alphanumeric content
            if not clean_word or not any(c.isalnum() for c in clean_word):
                continue

            bw = int(data['width'][i])
            bh = int(data['height'][i])
            if bw <= 1 or bh <= 2:
                continue

            tokens.append({
                "word": word,
                "clean_word": clean_word,
                "confidence": conf,
                "bbox": {
                    "left": int(data['left'][i]),
                    "top": int(data['top'][i]),
                    "width": bw,
                    "height": bh
                },
                "block_num": int(data['block_num'][i]),
                "par_num": int(data['par_num'][i]),
                "line_num": int(data['line_num'][i]),
                "word_num": int(data['word_num'][i])
            })
            valid_confidences.append(conf)
            full_text_parts.append(word)

        full_text = " ".join(full_text_parts)

        # Chemical formulae are structurally valid label evidence, but their
        # digits/subscripts make ordinary language-confidence heuristics unfair.
        # Keep the raw OCR metrics intact and derive a separate formula-aware
        # safety metric from the surrounding prose when formulae are present.
        token_formula_items = [ChemicalFormulaRecognizer.describe(t["word"]) for t in tokens]
        formula_token_indices = {idx for idx, item in enumerate(token_formula_items) if item is not None}
        formula_tokens = [tokens[idx] for idx in formula_token_indices]
        non_formula_tokens = [t for idx, t in enumerate(tokens) if idx not in formula_token_indices]

        # Compute alphabetic coherence and dictionary-like word counts
        alpha_tokens = [t for t in tokens if sum(c.isalpha() for c in t['clean_word']) >= 2]
        long_alpha_tokens = [t for t in tokens if sum(c.isalpha() for c in t['clean_word']) >= 4]
        total_chars = sum(len(t['clean_word']) for t in tokens)
        alpha_chars = sum(sum(c.isalpha() for c in t['clean_word']) for t in tokens)
        alpha_ratio = (alpha_chars / total_chars) if total_chars > 0 else 0.0

        if valid_confidences:
            avg_conf = float(np.mean(valid_confidences))
            median_conf = float(np.median(valid_confidences))
            min_conf = float(np.min(valid_confidences))
            low_conf_words = [t for t in tokens if t['confidence'] < 58.0]
            high_conf_words = [t for t in tokens if t['confidence'] >= 78.0]
            low_conf_pct = (len(low_conf_words) / len(valid_confidences)) * 100.0
            high_conf_pct = (len(high_conf_words) / len(valid_confidences)) * 100.0
        else:
            avg_conf = 0.0
            median_conf = 0.0
            min_conf = 0.0
            low_conf_words = []
            low_conf_pct = 100.0
            high_conf_pct = 0.0

        non_formula_confidences = [t["confidence"] for t in non_formula_tokens]
        formula_aware_conf = float(np.mean(non_formula_confidences)) if non_formula_confidences else avg_conf
        formula_heavy = len(formula_tokens) >= 2 and len(non_formula_tokens) >= 5
        safety_confidence = formula_aware_conf if formula_heavy else avg_conf
        safety_low_conf_pct = (
            (sum(1 for c in non_formula_confidences if c < 58.0) / len(non_formula_confidences)) * 100.0
            if formula_heavy and non_formula_confidences
            else low_conf_pct
        )

        # Check whether an explicit ingredient or allergen keyword was captured
        has_label_anchor = bool(re.search(
            r'\b(?:ingredients|contains|allergy|allergen|milk|wheat|peanut|soy|egg|sugar|water|salt|flour)\b',
            full_text,
            re.IGNORECASE
        ))

        # Calibrated structural quality score for choosing the best OCR pass (scales past short labels)
        word_score = min(1.0, len(long_alpha_tokens) / 14.0) * 0.55 + min(1.0, len(alpha_tokens) / 65.0) * 0.45
        conf_score = safety_confidence / 100.0
        anchor_bonus = 0.15 if has_label_anchor else 0.0
        formula_bonus = min(0.08, len(formula_tokens) * 0.02)
        pass_score = (conf_score * 0.40) + (word_score * 0.42) + (alpha_ratio * 0.18) + anchor_bonus + formula_bonus

        # Calibrated safety criteria for triggering UNABLE TO VERIFY
        is_uncertain = (
            len(alpha_tokens) < 5 or
            len(long_alpha_tokens) < 3 or
            safety_confidence < 55.0 or
            (median_conf < 55.0 and not formula_heavy) or
            safety_low_conf_pct > 45.0 or
            alpha_ratio < 0.52
        )

        uncertain_reasons: List[str] = []
        if len(alpha_tokens) < 5 or len(long_alpha_tokens) < 3:
            uncertain_reasons.append(f"Insufficient coherent words extracted ({len(alpha_tokens)} valid tokens)")
        if safety_confidence < 55.0:
            confidence_name = "Formula-aware OCR confidence" if formula_heavy else "Average OCR confidence"
            uncertain_reasons.append(f"{confidence_name} is below safety threshold ({safety_confidence:.1f}% < 55%)")
        if median_conf < 55.0 and safety_confidence >= 55.0 and not formula_heavy:
            uncertain_reasons.append(f"Median token confidence is low ({median_conf:.1f}% < 55%)")
        if safety_low_conf_pct > 45.0:
            uncertain_reasons.append(f"High ratio of uncertain tokens ({safety_low_conf_pct:.1f}% tokens below 58% confidence)")
        if alpha_ratio < 0.52 and tokens:
            uncertain_reasons.append(f"Low alphabetic coherence ({alpha_ratio * 100:.0f}% alphabetic characters)")

        return {
            "full_text": full_text,
            "tokens": tokens,
            "total_words": len(tokens),
            "alpha_word_count": len(alpha_tokens),
            "long_alpha_count": len(long_alpha_tokens),
            "alpha_ratio": round(alpha_ratio, 3),
            "avg_confidence": round(avg_conf, 1),
            "formula_aware_confidence": round(formula_aware_conf, 1),
            "safety_confidence": round(safety_confidence, 1),
            "median_confidence": round(median_conf, 1),
            "min_confidence": round(min_conf, 1),
            "high_conf_pct": round(high_conf_pct, 1),
            "low_conf_pct": round(low_conf_pct, 1),
            "low_conf_count": len(low_conf_words),
            "low_conf_words": [t["word"] for t in low_conf_words[:12]],
            "formula_token_indices": sorted(formula_token_indices),
            "formula_token_count": len(formula_tokens),
            "non_formula_word_count": len(non_formula_tokens),
            "formula_heavy": formula_heavy,
            "chemical_formulas": ChemicalFormulaRecognizer.extract(full_text),
            "has_label_anchor": has_label_anchor,
            "pass_score": round(pass_score, 4),
            "is_uncertain": is_uncertain,
            "uncertain_reasons": uncertain_reasons
        }

    @staticmethod
    def _run_formula_pass(image: np.ndarray) -> List[Dict[str, Any]]:
        """Run a notation-focused OCR pass and return formula evidence with boxes.

        This pass is intentionally not used as general text OCR.  The restricted
        character set makes subscript-heavy formulae easier to read, while the
        formula validator rejects arbitrary fragments produced from normal words.
        """
        if image is None:
            return []

        config = (
            "--oem 3 --psm 6 "
            "-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789()[]{}.,%+-"
        )
        data = pytesseract.image_to_data(image, config=config, output_type=pytesseract.Output.DICT)
        line_tokens: Dict[tuple, List[Dict[str, Any]]] = {}

        for i, raw in enumerate(data.get("text", [])):
            word = str(raw).strip()
            if not word:
                continue
            try:
                confidence = float(data["conf"][i])
            except (TypeError, ValueError):
                confidence = -1.0
            if confidence < 0:
                continue
            width = int(data["width"][i])
            height = int(data["height"][i])
            if width <= 1 or height <= 2:
                continue
            token = {
                "word": word,
                "confidence": confidence,
                "left": int(data["left"][i]),
                "top": int(data["top"][i]),
                "width": width,
                "height": height,
            }
            line_key = (int(data["block_num"][i]), int(data["par_num"][i]), int(data["line_num"][i]))
            line_tokens.setdefault(line_key, []).append(token)

        candidates: List[Dict[str, Any]] = []
        for tokens in line_tokens.values():
            tokens.sort(key=lambda t: t["left"])
            # Formulae can be emitted as one token or split across brackets and
            # subscripts. Inspect short neighboring runs on the same OCR line.
            for start in range(len(tokens)):
                joined = ""
                run: List[Dict[str, Any]] = []
                for end in range(start, min(len(tokens), start + 4)):
                    token = tokens[end]
                    if run:
                        previous = run[-1]
                        gap = token["left"] - (previous["left"] + previous["width"])
                        if gap > max(18, min(token["height"], previous["height"]) * 1.25):
                            break
                    run.append(token)
                    joined += token["word"]
                    item = ChemicalFormulaRecognizer.describe(joined)
                    if item is None:
                        continue
                    left = min(t["left"] for t in run)
                    top = min(t["top"] for t in run)
                    right = max(t["left"] + t["width"] for t in run)
                    bottom = max(t["top"] + t["height"] for t in run)
                    candidates.append({
                        **item,
                        "bbox": {"left": left, "top": top, "width": right - left, "height": bottom - top},
                        "confidence": round(float(np.mean([t["confidence"] for t in run])), 1),
                        "source": "formula-specific OCR",
                    })

        # Keep the strongest boxed observation per formula. A single formula
        # may appear in both a token run and an adjacent re-read.
        best_by_formula: Dict[str, Dict[str, Any]] = {}
        for item in candidates:
            identity = ChemicalFormulaRecognizer._lookup_key(str(item.get("formula", "")))
            existing = best_by_formula.get(identity)
            if existing is None or item["confidence"] > existing["confidence"]:
                best_by_formula[identity] = item
        return list(best_by_formula.values())

    @classmethod
    def _attach_formula_evidence(cls, result: Dict[str, Any], image: np.ndarray) -> Dict[str, Any]:
        """Merge ordinary OCR and formula-specific OCR into one transparent result."""
        standard_formulae = ChemicalFormulaRecognizer.extract(result.get("full_text", ""))
        specialist_formulae = cls._run_formula_pass(image)
        merged_formulae = ChemicalFormulaRecognizer.merge([standard_formulae, specialist_formulae])

        # Formula-only results may not be present in the prose OCR string. Add
        # them explicitly so semantic matching can use a confirmed reading, but
        # retain their source/bounding box separately for auditability.
        standard_keys = {
            ChemicalFormulaRecognizer._lookup_key(str(item.get("formula", "")))
            for item in standard_formulae
        }
        supplemental = [
            str(item.get("formula", ""))
            for item in specialist_formulae
            if ChemicalFormulaRecognizer._lookup_key(str(item.get("formula", ""))) not in standard_keys
        ]
        if supplemental:
            existing = result.get("full_text", "").strip()
            result["full_text"] = f"{existing} {' '.join(supplemental)}".strip()

        result["chemical_formulas"] = merged_formulae
        result["formula_boxes"] = specialist_formulae
        result["formula_specific_count"] = len(specialist_formulae)
        return result

    def extract_data(self, preprocessed_img: np.ndarray) -> Dict[str, Any]:
        """Single-image OCR extraction (backward-compatible API)."""
        res = self._run_tesseract_pass(preprocessed_img, psm=6)
        res["selected_variant"] = "deskewed_clahe"
        return res

    def extract_best(self, candidates: Dict[str, np.ndarray], quality_stats: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Fast multi-pass adaptive OCR selection:
        1. Evaluate 'deskewed_clahe' and 'deskewed_raw' (PSM 6) in parallel.
        2. Fast-path return when confident (>= 70%) and structurally readable (>= 8 long words).
        3. Otherwise probe 'flat_norm', 'inverted_clahe', 'adaptive', and 'PSM 4' in parallel.
        """
        os.environ.setdefault("OMP_THREAD_LIMIT", "1")
        primary_img = candidates.get("deskewed_clahe")
        raw_deskewed_img = candidates.get("deskewed_raw")
        flat_img = candidates.get("flat_norm")

        initial_jobs = []
        if primary_img is not None:
            initial_jobs.append(("deskewed_clahe (PSM 6)", primary_img))
        if raw_deskewed_img is not None:
            initial_jobs.append(("deskewed_raw (PSM 6)", raw_deskewed_img))
        if flat_img is not None:
            initial_jobs.append(("flat_norm (PSM 6)", flat_img))

        best_res: Optional[Dict[str, Any]] = None
        best_img = primary_img

        if initial_jobs:
            with ThreadPoolExecutor(max_workers=3) as pool:
                futures = [
                    (label, img, pool.submit(self._run_tesseract_pass, img, 6))
                    for label, img in initial_jobs
                ]
                for label, img, fut in futures:
                    cand_res = fut.result()
                    cand_res["selected_variant"] = label
                    if best_res is None or (
                        cand_res["pass_score"] > best_res["pass_score"] + 0.005
                        or (not cand_res["is_uncertain"] and cand_res["alpha_word_count"] >= best_res["alpha_word_count"] + 6)
                    ):
                        best_res = cand_res
                        best_img = img

        if best_res is None:
            best_res = self._run_tesseract_pass(primary_img, psm=6)
            best_res["selected_variant"] = "deskewed_clahe (PSM 6)"

        # Fast path: confident, readable label (2 passes total)
        if (
            not best_res["is_uncertain"]
            and best_res["safety_confidence"] >= 70.0
            and best_res["long_alpha_count"] >= 8
        ):
            return self._attach_formula_evidence(best_res, best_img)

        # Otherwise probe inverted polarity, adaptive threshold, and PSM 4 in parallel
        mean_val = float(np.mean(primary_img)) if primary_img is not None else 128.0
        probe_plan = []
        if mean_val < 125.0 or best_res["safety_confidence"] < 70.0 or best_res["long_alpha_count"] < 8:
            if "inverted_clahe" in candidates:
                probe_plan.append(("inverted_clahe (PSM 6)", candidates["inverted_clahe"], 6))
            if mean_val < 115.0 and "flat_inv" in candidates:
                probe_plan.append(("flat_inv (PSM 6)", candidates["flat_inv"], 6))
        if "adaptive" in candidates:
            probe_plan.append(("adaptive_threshold (PSM 6)", candidates["adaptive"], 6))
        if best_res["long_alpha_count"] < 8 and best_img is not None:
            base_name = best_res["selected_variant"].split(" ")[0]
            probe_plan.append((f"{base_name} (PSM 4)", best_img, 4))

        valid_probes = [(label, img_cand, psm) for label, img_cand, psm in probe_plan if img_cand is not None]
        if valid_probes:
            with ThreadPoolExecutor(max_workers=3) as pool:
                futures = [
                    (label, img_cand, pool.submit(self._run_tesseract_pass, img_cand, psm))
                    for label, img_cand, psm in valid_probes
                ]
                for label, img_cand, fut in futures:
                    cand_res = fut.result()
                    cand_res["selected_variant"] = label
                    if cand_res["pass_score"] > best_res["pass_score"] + 0.015:
                        best_res = cand_res
                        best_img = img_cand

        return self._attach_formula_evidence(best_res, best_img)

    @staticmethod
    def _build_flagged_token_indices(tokens: List[Dict[str, Any]], flagged_phrases: List[str]) -> set:
        """
        Match exact single-word and multi-word flagged phrases against OCR token sequence
        so short tokens never cause accidental substring highlights.
        """
        flagged_indices = set()
        if not tokens or not flagged_phrases:
            return flagged_indices

        norm_tokens = [re.sub(r'[^a-z0-9]', '', t['clean_word'].lower()) for t in tokens]
        sub_tokens = [
            [p for p in re.split(r'[^a-z0-9]+', t['clean_word'].lower()) if p]
            for t in tokens
        ]

        for phrase in flagged_phrases:
            phrase_words = [re.sub(r'[^a-z0-9]', '', w) for w in phrase.lower().split()]
            phrase_words = [w for w in phrase_words if w]
            if not phrase_words:
                continue

            n = len(phrase_words)
            if n == 1:
                target = phrase_words[0]
                for idx, tok in enumerate(norm_tokens):
                    if (
                        tok == target
                        or target in sub_tokens[idx]
                        or (len(target) >= 5 and target in tok)
                        or (len(target) >= 4 and tok.endswith(target))
                    ):
                        flagged_indices.add(idx)
            else:
                joined = "".join(phrase_words)
                for idx in range(len(norm_tokens)):
                    if idx <= len(norm_tokens) - n and norm_tokens[idx:idx + n] == phrase_words:
                        for k in range(idx, idx + n):
                            flagged_indices.add(k)
                    elif len(joined) >= 6 and joined in norm_tokens[idx]:
                        flagged_indices.add(idx)
        return flagged_indices

    @classmethod
    def draw_evidence_boxes(
        cls,
        canonical_bgr: np.ndarray,
        tokens: List[Dict[str, Any]],
        flagged_words: Optional[List[str]] = None,
        precautionary_words: Optional[List[str]] = None,
        expiry_words: Optional[List[str]] = None,
        show_all_verified: bool = False
    ) -> np.ndarray:
        """
        Overlay crisp evidence bounding boxes onto the canonical BGR image:
        - RED (semi-transparent fill + border): Matched direct allergen terms
        - AMBER: Low-confidence OCR tokens (< 58%) or precautionary mentions
        - BLUE: Detected expiry / shelf-life tokens
        - GREEN (optional): High-confidence non-flagged tokens
        """
        annotated = canonical_bgr.copy()
        overlay = canonical_bgr.copy()

        allergen_idxs = cls._build_flagged_token_indices(tokens, flagged_words or [])
        prec_idxs = cls._build_flagged_token_indices(tokens, precautionary_words or [])
        exp_idxs = cls._build_flagged_token_indices(tokens, expiry_words or [])

        # First pass: soft fill on allergen & precautionary boxes
        for idx, t in enumerate(tokens):
            b = t["bbox"]
            x, y, w, h = b["left"], b["top"], b["width"], b["height"]
            if idx in allergen_idxs:
                cv2.rectangle(overlay, (x, y), (x + w, y + h), (40, 40, 235), -1)
            elif idx in prec_idxs:
                cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 175, 245), -1)
            elif idx in exp_idxs:
                cv2.rectangle(overlay, (x, y), (x + w, y + h), (225, 130, 30), -1)

        cv2.addWeighted(overlay, 0.22, annotated, 0.78, 0, annotated)

        # Second pass: borders & compact callouts
        img_h, img_w = annotated.shape[:2]
        for idx, t in enumerate(tokens):
            b = t["bbox"]
            x, y, w, h = b["left"], b["top"], b["width"], b["height"]
            conf = t["confidence"]

            tag = None
            if idx in allergen_idxs:
                color = (0, 0, 225)
                thickness = 2
                tag = "ALLERGEN"
            elif idx in prec_idxs:
                color = (0, 150, 235)
                thickness = 2
                tag = "MAY CONTAIN"
            elif idx in exp_idxs:
                color = (210, 110, 15)
                thickness = 2
                tag = "DATE"
            elif conf < 58.0:
                color = (0, 165, 255)
                thickness = 2
                tag = f"? {conf:.0f}%"
            elif show_all_verified:
                color = (60, 185, 90)
                thickness = 1
            else:
                continue

            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, thickness)
            if tag:
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.38
                (tw, th), _ = cv2.getTextSize(tag, font, font_scale, 1)
                tag_y = max(th + 6, y - 3)
                tag_x = min(x, max(0, img_w - tw - 8))
                cv2.rectangle(annotated, (tag_x, tag_y - th - 4), (tag_x + tw + 6, tag_y + 2), color, -1)
                cv2.putText(annotated, tag, (tag_x + 3, tag_y - 2), font, font_scale, (255, 255, 255), 1, cv2.LINE_AA)

        return annotated
