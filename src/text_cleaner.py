"""
Text Cleaning, OCR Normalization & Label Semantic Zone Segmentation
Step 4 of Proposed Architecture (Slide 6): Text cleaning & ingredient identification
Seshadripuram Institute of Technology, Mysuru - AIML Miniproject (BCS586)
"""

import re
from typing import Dict, List, Tuple


class LabelTextCleaner:
    """
    Cleans raw OCR text and segments food packaging labels into semantic zones:
    - ingredients_text: Direct ingredient declaration
    - contains_text: Mandatory allergen summary ("Contains:", "Allergy Advice:")
    - precautionary_text: Cross-contamination warnings ("May contain...", "Facility...")
    - free_from_text: Explicit negative claims ("Gluten-free", "Free from...")
    - remainder_text: Unlabeled / header / nutritional lines
    """

    SECTION_MARKERS = [
        ("ingredients", r'\b(?:ingredients|composition|made\s+with)\s*[:\-]'),
        ("contains", r'\b(?:allergy\s+advice|allergen\s+information|allergen\s+declaration|allergens?|contains)\s*[:\-]'),
        ("precautionary", r'\b(?:may\s+contain(?:\s+traces\s+of)?|contains\s+traces\s+of|produced\s+in\s+a\s+facility|processed\s+in\s+a\s+facility|manufactured\s+in\s+a\s+facility|made\s+in\s+a\s+facility|manufactured\s+on\s+(?:shared\s+)?equipment|made\s+on\s+shared\s+equipment|packed\s+in\s+(?:an\s+environment|a\s+facility)|packaged\s+in\s+(?:an\s+environment|a\s+facility)|facility\s+that\s+(?:also\s+)?processes)\b'),
        ("free_from", r'\b(?:free\s+from\s+all|allergen[\-\s]+free|does\s+not\s+contain)\b'),
        ("meta_stop", r'\b(?:nutrition(?:al)?\s+(?:facts|information)|manufactured\s+by|marketed\s+by|packed\s+by|storage\s+instructions|net\s+wt|net\s+weight|mfd|mfg|pkd|exp(?:iry)?|best\s+before|use\s+by)\s*[:\-]?')
    ]

    @staticmethod
    def clean_ocr_text(raw_text: str) -> str:
        """
        Normalize raw OCR text:
        - Rejoin hyphenated line wraps (e.g., 'case-\\ninate' -> 'caseinate')
        - Collapse erratic whitespace and OCR border artifacts ('|', '~', '—')
        - Normalize INS / E-number spacing (e.g., 'E 322' -> 'E322', 'INS 220' -> 'INS 220')
        """
        if not raw_text:
            return ""

        text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
        # Join words broken across lines with hyphens
        text = re.sub(r'([A-Za-z]{2,})-\s*\n\s*([A-Za-z]{2,})', r'\1\2', text)
        # Replace separator rules (----, ====, ||||) with sentence breaks
        text = re.sub(r'[_\-=~|]{3,}', '. ', text)
        text = re.sub(r'[•●▪■◆]', ', ', text)
        # Normalize E-numbers like "E 322" -> "E322" and "INS220" -> "INS 220"
        text = re.sub(r'\bE\s+(\d{3,4}[a-z]?)\b', r'E\1', text, flags=re.IGNORECASE)
        text = re.sub(r'\bINS\s*(\d{3,4}[a-z]?)\b', r'INS \1', text, flags=re.IGNORECASE)
        # Collapse spaces/tabs while preserving single line structure, then normalize to single clean text
        text = re.sub(r'[ \t]+', ' ', text)
        text = re.sub(r'\n+', ' ', text)
        text = re.sub(r'\s{2,}', ' ', text)
        return text.strip()

    @classmethod
    def segment_zones(cls, text: str) -> Dict[str, str]:
        """
        Split cleaned label text into semantic zones so precautionary statements
        and 'free-from' claims are never misclassified as direct ingredients.
        """
        cleaned = cls.clean_ocr_text(text)
        if not cleaned:
            return {
                "cleaned_text": "",
                "ingredients_text": "",
                "contains_text": "",
                "precautionary_text": "",
                "free_from_text": "",
                "remainder_text": "",
                "has_structured_ingredients": False
            }

        # Split into sentence-like clauses by period/semicolon/newline-like breaks,
        # ALSO split right before strong section headers if periods were missed by OCR.
        split_pattern = (
            r'(?i)(?='
            r'\b(?:ingredients\s*[:\-]|(?:allergy\s+advice|allergen\s+information|allergen\s+declaration)\s*[:\-]?|allergens?\s*[:\-])'
            r'|\bcontains\s*[:\-]'
            r'|\bcontains\s+(?:[a-z]+\s+){0,2}ingredients\b'
            r'|\b(?:may\s+contain|contains\s+traces\s+of|produced\s+in\s+a\s+facility|processed\s+in\s+a\s+facility|manufactured\s+in\s+a\s+facility|made\s+in\s+a\s+facility|manufactured\s+on\s+(?:shared\s+)?equipment|made\s+on\s+shared\s+equipment|packed\s+in\s+(?:an\s+environment|a\s+facility)|packaged\s+in\s+(?:an\s+environment|a\s+facility)|facility\s+that\s+(?:also\s+)?processes)\b'
            r'|\b(?:free\s+from|does\s+not\s+contain|100%\s+free\s+of)\b'
            r'|\b(?:dairy|milk|gluten|wheat|soy|soya|peanut|peanuts|nut|nuts|egg|eggs|allergen)[\-\s]+free\b'
            r'|\b(?:mfd|mfg|pkd|exp(?:iry)?|best\s+before|use\s+by|net\s+wt|nutrition(?:al)?\s+facts|oil\s+separation|stir\s+well|store\s+in\s+a\s+cool)\b'
            r')'
        )
        # First break on explicit periods or colons before storage/instruction phrases (not decimal numbers like 12.5 or 8.7%)
        period_chunks = re.split(r'(?<!\d)\.(?!\d)\s*', cleaned)
        clauses: List[str] = []
        for chunk in period_chunks:
            chunk = chunk.strip()
            if not chunk:
                continue
            sub_parts = re.split(split_pattern, chunk)
            for sp in sub_parts:
                sp_clean = sp.strip(" .;")
                if sp_clean:
                    clauses.append(sp_clean)

        ingredients_parts: List[str] = []
        contains_parts: List[str] = []
        precautionary_parts: List[str] = []
        free_from_parts: List[str] = []
        remainder_parts: List[str] = []

        current_mode = "remainder"

        for clause in clauses:
            lower = clause.lower()

            if re.match(r'^(?:ingredients|composition|made\s+with)\s*[:\-]', lower):
                current_mode = "ingredients"
                ingredients_parts.append(clause)
            elif re.search(
                r'\b(?:may\s+contain|contains\s+traces\s+of|traces\s+of|produced\s+in\s+a\s+facility|processed\s+in\s+a\s+facility|manufactured\s+in\s+a\s+facility|made\s+in\s+a\s+facility|manufactured\s+on\s+(?:shared\s+)?equipment|made\s+on\s+shared\s+equipment|packed\s+in\s+(?:an\s+environment|a\s+facility)|packaged\s+in\s+(?:an\s+environment|a\s+facility)|shared\s+equipment|facility\s+handles|facility\s+(?:that\s+)?also\s+processes)\b',
                lower
            ):
                precautionary_parts.append(clause)
                # Precautionary notices are single-sentence advisories; do not let following
                # non-allergen storage/usage lines inherit precautionary mode.
                current_mode = "remainder"
            elif re.match(
                r'^(?:allergy\s+advice|allergen\s+information|allergen\s+declaration)\s*[:\-]?'
                r'|^allergens?\s*[:\-]'
                r'|^contains\s*[:\-]'
                r'|^contains\s+(?!traces\s+of\b)[a-z]',
                lower
            ):
                current_mode = "contains"
                contains_parts.append(clause)
            elif re.search(
                r'\b(?:free\s+from|does\s+not\s+contain|100%\s+free\s+of|allergen[\-\s]+free)\b'
                r'|^(?:dairy|milk|gluten|wheat|soy|soya|peanut|peanuts|nut|nuts|egg|eggs)[\-\s]+free\b',
                lower
            ):
                current_mode = "free_from"
                free_from_parts.append(clause)
            elif re.match(r'^(?:mfd|mfg|pkd|exp(?:iry)?|best\s+before|use\s+by|net\s+wt|nutrition(?:al)?\s+facts|oil\s+separation|stir\s+well|store\s+in\s+a\s+cool)\b', lower):
                current_mode = "remainder"
                remainder_parts.append(clause)
            else:
                if current_mode == "ingredients":
                    ingredients_parts.append(clause)
                elif current_mode == "contains":
                    contains_parts.append(clause)
                elif current_mode == "precautionary":
                    precautionary_parts.append(clause)
                elif current_mode == "free_from":
                    free_from_parts.append(clause)
                else:
                    remainder_parts.append(clause)

        return {
            "cleaned_text": cleaned,
            "ingredients_text": ". ".join(ingredients_parts),
            "contains_text": ". ".join(contains_parts),
            "precautionary_text": ". ".join(precautionary_parts),
            "free_from_text": ". ".join(free_from_parts),
            "remainder_text": ". ".join(remainder_parts),
            "has_structured_ingredients": bool(ingredients_parts or contains_parts)
        }

    @staticmethod
    def extract_ingredient_tokens(text: str) -> List[str]:
        """Parse comma-separated ingredient list tokens for display/inspection."""
        if not text:
            return []
        body = re.sub(r'^(?:ingredients|composition|made\s+with)\s*[:\-]\s*', '', text, flags=re.IGNORECASE)
        raw_items = re.split(r'[,;]+', body)
        return [item.strip(" .") for item in raw_items if len(item.strip(" .")) >= 2]
