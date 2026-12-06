"""Formula-aware parsing for food-label OCR.

Chemical notation is not ordinary language: subscripts, brackets, and polymer
suffixes routinely lower a general OCR engine's confidence.  This module keeps
formula recognition deliberately separate from allergen inference.  A molecular
formula alone usually cannot reveal its food source (for example C12H22O11 can
describe sucrose, lactose, or maltose), so only unambiguous, documented formula
aliases are allowed to affect an allergen result.
"""

import re
from typing import Any, Dict, Iterable, List, Optional


class ChemicalFormulaRecognizer:
    """Extract, normalize, and safely describe chemical formulae on food labels."""

    _SUBSCRIPT_TO_ASCII = str.maketrans({
        "₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4",
        "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9", "ₙ": "n",
        "₊": "+", "₋": "-",
    })
    _ASCII_TO_SUBSCRIPT = str.maketrans({
        "0": "₀", "1": "₁", "2": "₂", "3": "₃", "4": "₄",
        "5": "₅", "6": "₆", "7": "₇", "8": "₈", "9": "₉",
    })

    # These names are intentionally conservative.  Formulas with multiple
    # possible sources are described but never used to infer an allergen.
    _KNOWN_FORMULAS: Dict[str, Dict[str, Any]] = {
        "NACL": {
            "canonical": "NaCl",
            "name": "Sodium chloride",
            "role": "Salt",
            "allergen_key": None,
            "source_ambiguous": False,
        },
        "KIO3": {
            "canonical": "KIO3",
            "name": "Potassium iodate",
            "role": "Iodized-salt additive",
            "allergen_key": None,
            "source_ambiguous": False,
        },
        "NAHCO3": {
            "canonical": "NaHCO3",
            "name": "Sodium bicarbonate",
            "role": "Raising agent",
            "allergen_key": None,
            "source_ambiguous": False,
        },
        "NH4HCO3": {
            "canonical": "NH4HCO3",
            "name": "Ammonium bicarbonate",
            "role": "Raising agent",
            "allergen_key": None,
            "source_ambiguous": False,
        },
        "NA2S2O5": {
            "canonical": "Na2S2O5",
            "name": "Sodium metabisulfite",
            "role": "Sulfite preservative / flour treatment agent",
            "allergen_key": "sulfites",
            "source_ambiguous": False,
        },
        "CAH2PO42": {
            "canonical": "Ca(H2PO4)2",
            "name": "Monocalcium phosphate",
            "role": "Raising agent / texturizer",
            "allergen_key": None,
            "source_ambiguous": False,
        },
        "C6H10O5N": {
            "canonical": "(C6H10O5)n",
            "name": "Polysaccharide repeat unit",
            "role": "May describe starch or cellulose",
            "allergen_key": None,
            "source_ambiguous": True,
        },
        "C6H10O5": {
            "canonical": "C6H10O5",
            "name": "Polysaccharide repeat unit",
            "role": "May describe starch or cellulose",
            "allergen_key": None,
            "source_ambiguous": True,
        },
        "C12H22O11": {
            "canonical": "C12H22O11",
            "name": "Disaccharide formula",
            "role": "Could describe sucrose, lactose, or maltose",
            "allergen_key": None,
            "source_ambiguous": True,
        },
        "C51H98O6": {
            "canonical": "C51H98O6",
            "name": "Triglyceride formula",
            "role": "Fat/oil structure; source not determined by formula",
            "allergen_key": None,
            "source_ambiguous": True,
        },
        "C57H104O6": {
            "canonical": "C57H104O6",
            "name": "Triglyceride formula",
            "role": "Fat/oil structure; source not determined by formula",
            "allergen_key": None,
            "source_ambiguous": True,
        },
    }

    # Formula-like segments are deliberately allowed to retain brackets and
    # polymer suffixes.  Validation happens after normalization.
    _CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z0-9()\[\]{}·.+\-−₀-₉₊₋]+(?![A-Za-z0-9])")
    _ELEMENT_OR_GROUP_RE = re.compile(r"(?:[A-Z][a-z]?\d*|\([^()]+\)\d*)+")
    _VALID_ELEMENTS = {
        "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
        "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr",
        "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe",
        "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
        "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac",
        "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh",
        "Hs", "Mt", "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
    }

    @classmethod
    def normalize_notation(cls, raw: str) -> str:
        """Convert typographic formula notation to a stable ASCII representation."""
        if not raw:
            return ""
        normalized = raw.translate(cls._SUBSCRIPT_TO_ASCII)
        normalized = normalized.replace("−", "-").replace("–", "-").replace("—", "-")
        normalized = normalized.replace("[", "(").replace("{", "(")
        normalized = normalized.replace("]", ")").replace("}", ")")
        normalized = normalized.replace("·", ".")
        normalized = re.sub(r"\s+", "", normalized)
        return normalized.strip(".,;:")

    @classmethod
    def _lookup_key(cls, normalized: str) -> str:
        # Parentheses and a polymer suffix do not change formula identity for
        # the small, documented set above.  Keep atomic capitalization out of
        # matching because OCR regularly changes it.
        return re.sub(r"[^A-Za-z0-9]", "", normalized).upper()

    @classmethod
    def is_formula(cls, raw: str) -> bool:
        """Return True for a valid-looking chemical formula, not ordinary prose."""
        formula = cls.normalize_notation(raw)
        if not formula:
            return False
        key = cls._lookup_key(formula)
        if key in cls._KNOWN_FORMULAS:
            return True

        # Generic formula recognition requires at least one subscript/digit.
        # This rejects normal English words such as "Ingredients" while still
        # accepting unknown food-additive formulae.
        if not any(ch.isdigit() for ch in formula):
            return False
        if not re.fullmatch(r"[A-Za-z0-9()\.\+\-]+", formula):
            return False

        # Strip a trailing polymer multiplier (e.g. (C6H10O5)n) before
        # validating atom/group syntax.
        core = re.sub(r"(?<=[\)])(?:n|m)$", "", formula)
        core = re.sub(r"(?:n|m)$", "", core) if re.search(r"\d(?:n|m)$", core) else core
        if not core or not cls._ELEMENT_OR_GROUP_RE.fullmatch(core):
            return False
        atom_tokens = re.findall(r"([A-Z][a-z]?)(\d*)", core)
        if len(atom_tokens) < 2 or any(symbol not in cls._VALID_ELEMENTS for symbol, _ in atom_tokens):
            return False

        # Prevent a common OCR failure such as C57H49405 from masquerading as
        # valid chemistry. This deliberately only rejects wildly impossible
        # carbon/hydrogen ratios; it does not attempt to validate general
        # molecular structure.
        counts: Dict[str, int] = {}
        for symbol, amount in atom_tokens:
            counts[symbol] = counts.get(symbol, 0) + int(amount or "1")
        if "C" in counts and "H" in counts and counts["H"] > (counts["C"] * 2 + 20):
            return False
        return True

    @classmethod
    def display_formula(cls, raw: str) -> str:
        """Render regular digits as chemical subscripts for readable UI evidence."""
        normalized = cls.normalize_notation(raw)
        return normalized.translate(cls._ASCII_TO_SUBSCRIPT)

    @classmethod
    def describe(cls, raw: str) -> Optional[Dict[str, Any]]:
        """Create an explainable record for one formula-like string."""
        normalized = cls.normalize_notation(raw)
        if not cls.is_formula(normalized):
            return None

        known = cls._KNOWN_FORMULAS.get(cls._lookup_key(normalized), {})
        canonical = known.get("canonical", normalized)
        source_ambiguous = bool(known.get("source_ambiguous", True))
        return {
            "raw_formula": raw,
            "formula": canonical,
            "display_formula": cls.display_formula(canonical),
            "name": known.get("name", "Chemical formula"),
            "role": known.get("role", "Chemical notation detected; source requires label context"),
            "allergen_key": known.get("allergen_key"),
            "source_ambiguous": source_ambiguous,
            "safety_note": (
                "Formula alone does not identify the food source or establish an allergen."
                if source_ambiguous
                else "Formula maps to a specific food-label ingredient or additive."
            ),
        }

    @classmethod
    def extract(cls, text: str) -> List[Dict[str, Any]]:
        """Extract de-duplicated formula evidence from arbitrary OCR text."""
        if not text:
            return []

        extracted: List[Dict[str, Any]] = []
        seen = set()
        normalized_text = text.translate(cls._SUBSCRIPT_TO_ASCII)
        for raw_candidate in cls._CANDIDATE_RE.findall(normalized_text):
            # OCR often keeps comma-separated formulae in one token, especially
            # when the printed values use subscripts. Consider both the complete
            # run and each comma/semicolon segment (e.g. {NaHCO3,NH4HCO3}).
            candidates = [raw_candidate, *re.split(r"[,;]", raw_candidate)]
            for candidate in candidates:
                # OCR sometimes returns a surrounding punctuation/bracket fragment.
                candidate = candidate.strip(".,;:")
                if not candidate:
                    continue
                item = cls.describe(candidate)
                if item is None:
                    continue
                identity = cls._lookup_key(item["formula"])
                if identity in seen:
                    continue
                seen.add(identity)
                extracted.append(item)
        return extracted

    @classmethod
    def merge(cls, groups: Iterable[Iterable[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        """Merge formula records from standard and formula-specific OCR passes."""
        merged: List[Dict[str, Any]] = []
        seen = set()
        for group in groups:
            for item in group:
                identity = cls._lookup_key(str(item.get("formula", "")))
                if not identity or identity in seen:
                    continue
                seen.add(identity)
                merged.append(item)
        return merged
