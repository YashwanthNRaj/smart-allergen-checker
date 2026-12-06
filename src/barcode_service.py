"""
Barcode Scanner & Open Food Facts API Integration (Optional Module - Slide 2, 6, 8)
Seshadripuram Institute of Technology, Mysuru - AIML Miniproject (BCS586)
"""

import cv2
import numpy as np
import requests
from typing import Dict, Any, Optional, Tuple, List


class BarcodeService:
    """
    Service for 1D EAN-13/UPC barcode detection (OpenCV BarcodeDetector + pure-NumPy
    run-length scanline decoder), demo barcode generation, and Open Food Facts lookup.
    """

    DEMO_PRODUCTS = {
        "3017620422003": {
            "name": "Nutella Hazelnut Spread",
            "brand": "Ferrero",
            "ingredients": "Sugar, Palm Oil, Hazelnuts (13%), Skimmed Milk Powder (8.7%), Fat-Reduced Cocoa (7.4%), Emulsifier: Lecithins (Soya), Vanillin.",
            "allergens": ["Milk", "Soybeans", "Nuts (Hazelnuts)"],
            "nutriscore": "E"
        },
        "7622210449283": {
            "name": "Oreo Original Sandwich Biscuits",
            "brand": "Mondelez",
            "ingredients": "Wheat flour, Sugar, Palm oil, Rapeseed oil, Fat-reduced cocoa powder 4.3%, Wheat starch, Glucose-fructose syrup, Raising agents (potassium carbonates, ammonium carbonates, sodium carbonates), Salt, Emulsifier (soya lecithin), Acidity regulator (sodium hydroxide), Flavouring.",
            "allergens": ["Wheat / Gluten", "Soya"],
            "nutriscore": "E"
        },
        "5000159461122": {
            "name": "Snickers Chocolate Bar",
            "brand": "Mars",
            "ingredients": "Sugar, Peanuts, Glucose syrup, Skimmed milk powder, Cocoa butter, Cocoa mass, Sunflower oil, Palm fat, Lactose and protein from whey (from milk), Whey powder (from milk), Milk fat, Emulsifier (soya lecithin), Salt, Coconut oil, Egg white powder, Milk protein.",
            "allergens": ["Peanuts", "Milk", "Eggs", "Soya"],
            "nutriscore": "E"
        },
        "8901262010047": {
            "name": "Amul Pasteurised Butter",
            "brand": "Amul",
            "ingredients": "Butter (Milk Fat), Common Salt. Contains Permitted Natural Colour (Annatto).",
            "allergens": ["Milk"],
            "nutriscore": "D"
        },
        "5000157024671": {
            "name": "Kellogg's Corn Flakes",
            "brand": "Kellogg's",
            "ingredients": "Milled corn, Sugar, Malt flavouring (Barley), High fructose corn syrup, Salt, Vitamins & Minerals.",
            "allergens": ["Barley (Malt / Gluten)"],
            "nutriscore": "B"
        },
        "8901063019126": {
            "name": "Britannia Good Day Cashew Cookies",
            "brand": "Britannia",
            "ingredients": "Refined Wheat Flour (Maida), Sugar, Palm Oil, Cashew Bits (5%), Butter, Milk Solids, Invert Syrup, Raising Agents, Emulsifiers (Soya Lecithin), Salt.",
            "allergens": ["Wheat / Gluten", "Tree Nuts (Cashew)", "Milk", "Soya"],
            "nutriscore": "D"
        }
    }

    _L_CODES = ["0001101", "0011001", "0010011", "0111101", "0100011", "0110001", "0101111", "0111011", "0110111", "0001011"]
    _G_CODES = ["0100111", "0110011", "0011011", "0100001", "0011101", "0111001", "0000101", "0010001", "0001001", "0010111"]
    _R_CODES = ["1110010", "1100110", "1101100", "1000010", "1011100", "1001110", "1010000", "1000100", "1001000", "1110100"]
    _FIRST_PARITY = ["LLLLLL", "LLGLGG", "LLGGLG", "LLGGGL", "LGLLGG", "LGGLLG", "LGGGLL", "LGLGLG", "LGLGGL", "LGGLGL"]

    _L_MAP = {pat: str(i) for i, pat in enumerate(_L_CODES)}
    _G_MAP = {pat: str(i) for i, pat in enumerate(_G_CODES)}
    _R_MAP = {pat: str(i) for i, pat in enumerate(_R_CODES)}
    _PARITY_MAP = {p: str(i) for i, p in enumerate(_FIRST_PARITY)}

    @classmethod
    def generate_ean13_image(cls, code: str, bar_width: int = 4, height: int = 160) -> Optional[np.ndarray]:
        """Generate a scannable EAN-13 barcode image for testing and viva demos."""
        digits = "".join(c for c in code if c.isdigit())
        if len(digits) != 13:
            return None

        first = int(digits[0])
        parity = cls._FIRST_PARITY[first]
        bits = "101"
        for idx, ch in enumerate(digits[1:7]):
            d = int(ch)
            bits += cls._L_CODES[d] if parity[idx] == "L" else cls._G_CODES[d]
        bits += "01010"
        for ch in digits[7:13]:
            bits += cls._R_CODES[int(ch)]
        bits += "101"

        quiet = max(36, bar_width * 11)
        total_w = len(bits) * bar_width + 2 * quiet
        total_h = height + 54
        img = np.full((total_h, total_w, 3), 255, dtype=np.uint8)

        for i, bit in enumerate(bits):
            if bit == "1":
                x0 = quiet + i * bar_width
                cv2.rectangle(img, (x0, 20), (x0 + bar_width - 1, height), (0, 0, 0), -1)

        cv2.putText(
            img,
            f"{digits[0]}  {digits[1:7]}  {digits[7:13]}",
            (quiet - 14, height + 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (20, 20, 20),
            2,
            cv2.LINE_AA
        )
        return img

    @classmethod
    def _decode_ean13_from_bits(cls, bit_str: str) -> Optional[str]:
        """Decode 95-bit EAN-13 sequence and verify parity + check digit."""
        if len(bit_str) != 95:
            return None
        if bit_str[:3] != "101" or bit_str[45:50] != "01010" or bit_str[92:95] != "101":
            return None

        parity_seq = []
        left_digits: List[str] = []
        for idx in range(6):
            chunk = bit_str[3 + idx * 7: 3 + (idx + 1) * 7]
            if chunk in cls._L_MAP:
                parity_seq.append("L")
                left_digits.append(cls._L_MAP[chunk])
            elif chunk in cls._G_MAP:
                parity_seq.append("G")
                left_digits.append(cls._G_MAP[chunk])
            else:
                return None

        first_digit = cls._PARITY_MAP.get("".join(parity_seq))
        if first_digit is None:
            return None

        right_digits: List[str] = []
        for idx in range(6):
            chunk = bit_str[50 + idx * 7: 50 + (idx + 1) * 7]
            if chunk in cls._R_MAP:
                right_digits.append(cls._R_MAP[chunk])
            else:
                return None

        code = first_digit + "".join(left_digits) + "".join(right_digits)
        chk_sum = sum(int(d) * (1 if i % 2 == 0 else 3) for i, d in enumerate(code[:12]))
        expected_chk = (10 - (chk_sum % 10)) % 10
        return code if expected_chk == int(code[12]) else None

    @classmethod
    def _decode_ean13_scanlines(cls, bgr_image: np.ndarray) -> Tuple[Optional[str], Optional[Tuple[int, int, int, int]]]:
        """
        Pure-NumPy multi-scanline 1D EAN-13 decoder fallback (samples horizontal lines,
        resamples dark/light span between first and last bar to 95 modules, verifies guards & checksum).
        """
        gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        h, w = binary.shape
        if h < 20 or w < 95:
            return None, None

        for frac in (0.35, 0.45, 0.50, 0.55, 0.25, 0.65):
            y = int(h * frac)
            row = (binary[y, :] < 128).astype(np.uint8)
            dark_indices = np.where(row == 1)[0]
            if len(dark_indices) < 20:
                continue

            x_start, x_end = int(dark_indices[0]), int(dark_indices[-1])
            span_w = x_end - x_start + 1
            if span_w < 95:
                continue

            # Sample center of each of the 95 EAN-13 modules
            module_width = span_w / 95.0
            bits = []
            for m in range(95):
                cx = min(w - 1, int(round(x_start + (m + 0.5) * module_width)))
                bits.append("1" if row[cx] == 1 else "0")
            bit_str = "".join(bits)

            decoded = cls._decode_ean13_from_bits(bit_str) or cls._decode_ean13_from_bits(bit_str[::-1])
            if decoded:
                # Find vertical extent around the scanline
                col_slice = binary[:, x_start:x_end + 1] < 128
                active_rows = np.where(np.sum(col_slice, axis=1) > span_w * 0.15)[0]
                y_top = int(active_rows[0]) if len(active_rows) else max(0, y - 30)
                y_bot = int(active_rows[-1]) if len(active_rows) else min(h - 1, y + 30)
                return decoded, (x_start, y_top, x_end, y_bot)

        return None, None

    @classmethod
    def detect_barcode_from_image(cls, bgr_image: np.ndarray) -> Tuple[Optional[str], Optional[np.ndarray]]:
        """
        Detect and decode 1D barcode from image using OpenCV BarcodeDetector
        (compatible with OpenCV 4 & 5 APIs) plus scanline EAN-13 decoder fallback.
        """
        if bgr_image is None or bgr_image.size == 0:
            return None, None

        gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        candidates = [
            (bgr_image, 0),
            (cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR), 0),
            (cv2.resize(bgr_image, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC), 0),
            (cv2.rotate(bgr_image, cv2.ROTATE_90_CLOCKWISE), 90),
        ]

        if hasattr(cv2, "barcode"):
            detector = cv2.barcode.BarcodeDetector()
            for cand_img, rot_deg in candidates:
                try:
                    if hasattr(detector, "detectAndDecodeWithType"):
                        retval, decoded_info, _, points = detector.detectAndDecodeWithType(cand_img)
                    else:
                        res = detector.detectAndDecode(cand_img)
                        if len(res) == 4:
                            retval, decoded_info, _, points = res
                        else:
                            code_str, points, _ = res
                            retval = bool(code_str)
                            decoded_info = (code_str,) if code_str else ()

                    if retval and decoded_info:
                        codes = [c for c in decoded_info if c] if isinstance(decoded_info, (list, tuple)) else [decoded_info]
                        if codes:
                            annotated = cand_img.copy()
                            if points is not None and len(points) > 0:
                                pts = np.int32(points[0])
                                cv2.polylines(annotated, [pts], isClosed=True, color=(16, 185, 129), thickness=3)
                            if rot_deg == 90:
                                annotated = cv2.rotate(annotated, cv2.ROTATE_90_COUNTERCLOCKWISE)
                            return codes[0], annotated
                except Exception:
                    continue

        # Fallback: Pure-NumPy EAN-13 scanline decoder (handles crisp digital & rotated images)
        for cand_img, rot_deg in ((bgr_image, 0), (cv2.rotate(bgr_image, cv2.ROTATE_90_CLOCKWISE), 90)):
            code, bbox = cls._decode_ean13_scanlines(cand_img)
            if code and bbox:
                annotated = cand_img.copy()
                x1, y1, x2, y2 = bbox
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (16, 185, 129), 3)
                if rot_deg == 90:
                    annotated = cv2.rotate(annotated, cv2.ROTATE_90_COUNTERCLOCKWISE)
                return code, annotated

        return None, None

    @classmethod
    def lookup_product(cls, barcode: str, allow_network: bool = True) -> Dict[str, Any]:
        """Query Open Food Facts REST API v2 with local verified catalog fallback."""
        barcode = barcode.strip().replace(" ", "").replace("-", "")
        if not barcode:
            return {"status": "not_found", "source": "None", "barcode": "", "message": "Enter a valid barcode number."}

        if allow_network:
            url = f"https://world.openfoodfacts.org/api/v2/product/{barcode}.json"
            headers = {"User-Agent": "SmartAllergenChecker - Miniproject BCS586 - Student Research"}
            try:
                resp = requests.get(url, headers=headers, timeout=3.5)
                if resp.status_code == 200:
                    data = resp.json()
                    if data.get("status") == 1 and "product" in data:
                        prod = data["product"]
                        ingredients = prod.get("ingredients_text_en") or prod.get("ingredients_text") or ""
                        allergens_tags = prod.get("allergens_tags", [])
                        clean_allergens = [a.replace("en:", "").replace("-", " ").title() for a in allergens_tags]
                        return {
                            "status": "success",
                            "source": "Open Food Facts Live API",
                            "barcode": barcode,
                            "product_name": prod.get("product_name") or "Unknown Product",
                            "brands": prod.get("brands") or "Unknown Brand",
                            "ingredients_text": ingredients,
                            "allergens_tags": clean_allergens,
                            "nutriscore_grade": (prod.get("nutriscore_grade") or "N/A").upper(),
                            "image_url": prod.get("image_front_url") or prod.get("image_url")
                        }
            except Exception:
                pass

        if barcode in cls.DEMO_PRODUCTS:
            demo = cls.DEMO_PRODUCTS[barcode]
            return {
                "status": "success",
                "source": "Local Verified Product Catalog",
                "barcode": barcode,
                "product_name": demo["name"],
                "brands": demo["brand"],
                "ingredients_text": demo["ingredients"],
                "allergens_tags": demo["allergens"],
                "nutriscore_grade": demo["nutriscore"],
                "image_url": None
            }

        return {
            "status": "not_found",
            "source": "None",
            "barcode": barcode,
            "message": f"Barcode '{barcode}' was not found in Open Food Facts or local catalog."
        }
