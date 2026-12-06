"""
Expiry & Manufacturing Date Parser for Food Packaging (Optional Module - Slide 2 & 6)
Seshadripuram Institute of Technology, Mysuru - AIML Miniproject (BCS586)
"""

import calendar
import re
from datetime import date, timedelta
from typing import Dict, List, Any, Optional


class ExpiryDetector:
    """
    Extracts Expiration Date (EXP), Best Before Date (BBD / USE BY),
    and Manufacturing Date (MFD / PKD) from OCR label text with digit repair.
    """

    MONTH_MAP = {
        'jan': 1, 'january': 1,
        'feb': 2, 'february': 2,
        'mar': 3, 'march': 3,
        'apr': 4, 'april': 4,
        'may': 5,
        'jun': 6, 'june': 6,
        'jul': 7, 'july': 7,
        'aug': 8, 'august': 8,
        'sep': 9, 'sept': 9, 'september': 9,
        'oct': 10, 'october': 10,
        'nov': 11, 'november': 11,
        'dec': 12, 'december': 12
    }

    @staticmethod
    def _repair_ocr_digits(token: str) -> str:
        """Fix common OCR letter-digit substitutions inside numeric date tokens (e.g. 15/O1/2026)."""
        if re.search(r'[\/\-]', token):
            repaired = token.replace('O', '0').replace('o', '0').replace('I', '1').replace('l', '1')
            return repaired
        return token

    @classmethod
    def parse_date_str(cls, date_str: str) -> Optional[date]:
        """Parse common packaged food date formats accurately."""
        clean = cls._repair_ocr_digits(date_str.strip())
        clean = re.sub(r'[^\w\/\-\.\s]', ' ', clean).strip()

        # Format 1: DD/MM/YYYY or DD-MM-YY or DD.MM.YYYY
        m = re.match(r'^(\d{1,2})[\/\-\.](\d{1,2})[\/\-\.](\d{2,4})$', clean)
        if m:
            d, mth, yr = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if yr < 100:
                yr += 2000
            # Handle US MM/DD/YYYY gracefully if day > 12 in middle position
            if mth > 12 and d <= 12:
                d, mth = mth, d
            try:
                return date(yr, mth, d)
            except ValueError:
                pass

        # Format 2: YYYY-MM-DD
        m = re.match(r'^(\d{4})[\/\-\.](\d{1,2})[\/\-\.](\d{1,2})$', clean)
        if m:
            yr, mth, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
            try:
                return date(yr, mth, d)
            except ValueError:
                pass

        # Format 3: MM/YYYY or MM/YY (uses actual last day of month)
        m = re.match(r'^(\d{1,2})[\/\-\.](\d{2,4})$', clean)
        if m:
            mth, yr = int(m.group(1)), int(m.group(2))
            if yr < 100:
                yr += 2000
            if 1 <= mth <= 12:
                last_day = calendar.monthrange(yr, mth)[1]
                return date(yr, mth, last_day)

        # Format 4: DD MMM YYYY or MMM YYYY (e.g. 15 OCT 2026 or NOV 2026)
        parts = clean.split()
        if len(parts) >= 2 and parts[-1].isdigit():
            yr = int(parts[-1])
            if yr < 100:
                yr += 2000
            mth_name = parts[-2].lower()
            if mth_name in cls.MONTH_MAP:
                mth = cls.MONTH_MAP[mth_name]
                if len(parts) >= 3 and parts[-3].isdigit():
                    d = int(parts[-3])
                else:
                    d = calendar.monthrange(yr, mth)[1]
                try:
                    return date(yr, mth, d)
                except ValueError:
                    pass

        return None

    @classmethod
    def detect_dates(cls, text: str, reference_date: Optional[date] = None) -> Dict[str, Any]:
        """Scan extracted label text for Expiry, Best Before, and MFD/PKD dates."""
        if not text:
            return {
                "status": "NOT_DETECTED",
                "status_message": "No text available for date extraction.",
                "expiry_date": None,
                "mfd_date": None,
                "days_remaining": None,
                "raw_expiry_matches": [],
                "raw_mfd_matches": [],
                "date_highlight_tokens": []
            }

        if reference_date is None:
            reference_date = date.today()

        expiry_keywords = r'(?:exp(?:iry)?(?:\s*date)?|best\s*before|use\s*by|bbd|bb|valid\s*upto|consume\s*before)'
        mfd_keywords = r'(?:mfd|mfg|pkd|packed\s*on|date\s*of\s*mfg|manufactur(?:ed|ing))'

        date_token_pattern = (
            r'([0-9OoIl]{1,2}[\/\-\.][0-9OoIl]{1,2}[\/\-\.][0-9OoIl]{2,4}'
            r'|[0-9OoIl]{4}[\/\-\.][0-9OoIl]{1,2}[\/\-\.][0-9OoIl]{1,2}'
            r'|[0-9OoIl]{1,2}[\/\-\.][0-9OoIl]{2,4}'
            r'|(?:\d{1,2}\s+)?(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+\d{2,4})'
        )

        expiry_matches: List[Dict[str, Any]] = []
        mfd_matches: List[Dict[str, Any]] = []
        highlight_tokens: List[str] = []

        pattern_exp = rf'{expiry_keywords}[\s\.:\-_]+{date_token_pattern}'
        for match in re.finditer(pattern_exp, text, re.IGNORECASE):
            raw_match = match.group(0)
            date_part = match.group(1)
            parsed = cls.parse_date_str(date_part)
            if parsed:
                expiry_matches.append({"raw": raw_match, "token": date_part, "date": parsed})
                highlight_tokens.append(date_part)

        pattern_mfd = rf'{mfd_keywords}[\s\.:\-_]+{date_token_pattern}'
        for match in re.finditer(pattern_mfd, text, re.IGNORECASE):
            raw_match = match.group(0)
            date_part = match.group(1)
            parsed = cls.parse_date_str(date_part)
            if parsed:
                mfd_matches.append({"raw": raw_match, "token": date_part, "date": parsed})
                highlight_tokens.append(date_part)

        # Support relative shelf-life statements like "Best before 6 months from PKD"
        detected_mfd = mfd_matches[0]["date"] if mfd_matches else None
        if not expiry_matches and detected_mfd:
            rel_match = re.search(
                r'best\s+before\s+(\d{1,2})\s+(month|months|day|days|year|years)\s+from\s+(?:pkd|mfd|mfg|manufacture)',
                text,
                re.IGNORECASE
            )
            if rel_match:
                qty = int(rel_match.group(1))
                unit = rel_match.group(2).lower()
                if "day" in unit:
                    derived = detected_mfd + timedelta(days=qty)
                elif "month" in unit:
                    derived = detected_mfd + timedelta(days=qty * 30)
                else:
                    derived = detected_mfd + timedelta(days=qty * 365)
                expiry_matches.append({"raw": rel_match.group(0), "token": rel_match.group(0), "date": derived})

        status = "NOT_DETECTED"
        days_diff = None
        detected_exp = None
        status_message = "No clear expiry date visible in extracted text."

        if expiry_matches:
            detected_exp = expiry_matches[0]["date"]
            days_diff = (detected_exp - reference_date).days
            if days_diff < 0:
                status = "EXPIRED"
                status_message = f"Expired {-days_diff} day(s) ago ({detected_exp.strftime('%d-%b-%Y')})."
            elif days_diff <= 30:
                status = "EXPIRING_SOON"
                status_message = f"Expiring soon in {days_diff} day(s) ({detected_exp.strftime('%d-%b-%Y')})."
            else:
                status = "SAFE_SHELF_LIFE"
                status_message = f"Within date: {days_diff} day(s) remaining ({detected_exp.strftime('%d-%b-%Y')})."

        return {
            "status": status,
            "status_message": status_message,
            "expiry_date": detected_exp.strftime("%d-%b-%Y") if detected_exp else None,
            "mfd_date": detected_mfd.strftime("%d-%b-%Y") if detected_mfd else None,
            "days_remaining": days_diff,
            "raw_expiry_matches": [m["raw"] for m in expiry_matches],
            "raw_mfd_matches": [m["raw"] for m in mfd_matches],
            "date_highlight_tokens": highlight_tokens
        }
