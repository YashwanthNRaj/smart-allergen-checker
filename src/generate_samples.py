"""
Generate Realistic & Challenging Packaged Food Labels + Sample Barcodes
Covers clean labels, hidden chemical/Indian synonyms, dark wrappers, skewed scans,
uneven lighting, false-positive traps, cropped fragments, and blurry labels.
Seshadripuram Institute of Technology, Mysuru - AIML Miniproject (BCS586)
"""

import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import cv2
import numpy as np

from src.barcode_service import BarcodeService


def _load_font(size: int, bold: bool = False):
    """Load a crisp TrueType font across macOS/Linux/Windows with fallback."""
    candidates = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default(size=size)


def create_sample_labels(output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    bold_24 = _load_font(24, bold=True)
    reg_18 = _load_font(18, bold=False)
    reg_16 = _load_font(16, bold=False)

    labels = [
        {
            "filename": "1_choco_biscuit_dairy_soy.png",
            "title": "DELIGHT CHOCO-CHIP COOKIES",
            "lines": [
                "NET WT: 150g | BATCH #CK-902",
                "--------------------------------------------------",
                "INGREDIENTS: Refined Wheat Flour (Maida), Sugar,",
                "Hydrogenated Vegetable Fat, Dark Chocolate Chips",
                "(Sugar, Cocoa Butter, Soya Lecithin, Vanilla),",
                "Whey Protein Concentrate, Sodium Caseinate,",
                "Skimmed Milk Powder, Raising Agents (500ii),",
                "Iodized Salt, Artificial Vanilla Flavoring.",
                "--------------------------------------------------",
                "ALLERGY ADVICE: Contains Wheat, Soy, Milk.",
                "May contain traces of Peanuts and Tree Nuts.",
                "MFD: 15/04/2026    EXP: 15/12/2026"
            ],
            "bg_color": (253, 252, 248),
            "text_color": (25, 25, 25),
            "accent_color": (160, 82, 45),
            "mode": "clean"
        },
        {
            "filename": "2_peanut_almond_bar.png",
            "title": "PRO-CRUNCH ENERGY PROTEIN BAR",
            "lines": [
                "HIGH PROTEIN SNACK | 20g PROTEIN",
                "--------------------------------------------------",
                "INGREDIENTS: Rolled Oats, Roasted Peanuts (24%),",
                "Honey, Almond Butter, Peanut Flour, Cocoa Mass,",
                "Brown Rice Syrup, Sea Salt, Natural Tocopherols.",
                "--------------------------------------------------",
                "CONTAINS: Peanuts, Tree Nuts (Almonds).",
                "Manufactured in a facility that also processes",
                "Sesame Seeds and Egg products.",
                "MFG: 01/06/2026    BEST BEFORE: 01/01/2027"
            ],
            "bg_color": (253, 252, 248),
            "text_color": (25, 25, 25),
            "accent_color": (198, 120, 20),
            "mode": "clean"
        },
        {
            "filename": "3_safe_organic_mango.png",
            "title": "NATURE PURE DRIED MANGO CRISPS",
            "lines": [
                "100% ORGANIC VEGAN SNACK",
                "--------------------------------------------------",
                "INGREDIENTS: Freeze-Dried Alphonso Mango,",
                "Organic Raw Cane Sugar, Ascorbic Acid (Vitamin C),",
                "Citric Acid (Acidity Regulator).",
                "--------------------------------------------------",
                "FREE FROM ALL 14 MAJOR ALLERGENS.",
                "No Artificial Preservatives or Additives.",
                "PKD: 10/02/2026    USE BY: 10/02/2028"
            ],
            "bg_color": (253, 252, 248),
            "text_color": (25, 25, 25),
            "accent_color": (34, 139, 34),
            "mode": "clean"
        },
        {
            "filename": "4_degraded_blurry_label.png",
            "title": "UNKNOWN CRUNCHY SNACKS",
            "lines": [
                "NET WT: 100g",
                "INGR... Fl... Sug... Hydr... Fat...",
                "P-nut pa... Trac... of m...k...",
                "B.No: 9482   Exp: ??"
            ],
            "bg_color": (245, 245, 245),
            "text_color": (60, 60, 60),
            "accent_color": (128, 128, 128),
            "mode": "blur"
        },
        {
            "filename": "5_expired_artisan_bread.png",
            "title": "GOLDEN HARVEST MULTIGRAIN BREAD",
            "lines": [
                "AUTHENTIC STONE-GROUND BAKERY",
                "--------------------------------------------------",
                "INGREDIENTS: Enriched Wheat Flour, Water,",
                "Malted Barley Flour, Vital Wheat Gluten, Yeast,",
                "Soybean Oil, Sesame Seed Topping, Salt.",
                "--------------------------------------------------",
                "CONTAINS: Wheat, Gluten, Soy, Sesame.",
                "MFD: 01/01/2026    EXP: 15/01/2026"
            ],
            "bg_color": (253, 252, 248),
            "text_color": (25, 25, 25),
            "accent_color": (139, 69, 19),
            "mode": "clean"
        },
        {
            "filename": "6_dark_chocolate_cocoa_butter.png",
            "title": "NOIR 85% VEGAN DARK CHOCOLATE",
            "lines": [
                "SINGLE ORIGIN CACAO | PLANT BASED",
                "--------------------------------------------------",
                "INGREDIENTS: Cocoa Mass, Organic Cane Sugar,",
                "Cocoa Butter, Fat-Reduced Cocoa Powder,",
                "Sunflower Lecithin, Madagascar Vanilla Extract.",
                "--------------------------------------------------",
                "DAIRY-FREE AND GLUTEN-FREE FORMULA.",
                "MFD: 10/08/2026    BEST BEFORE: 10/08/2028"
            ],
            "bg_color": (34, 24, 20),
            "text_color": (245, 240, 232),
            "accent_color": (92, 61, 46),
            "mode": "dark_wrapper"
        },
        {
            "filename": "7_skewed_oat_milk_gluten_free.png",
            "title": "PLANT BARISTA OAT & COCONUT BLEND",
            "lines": [
                "GLUTEN-FREE | DAIRY-FREE | SOY-FREE",
                "--------------------------------------------------",
                "INGREDIENTS: Filtered Water, Certified Gluten-Free",
                "Oat Milk (12%), Coconut Milk (6%), Buckwheat Flour,",
                "Rapeseed Oil, Calcium Carbonate, Sea Salt.",
                "--------------------------------------------------",
                "FREE FROM MILK, SOY, PEANUTS AND TREE NUTS.",
                "PKD: 01/09/2026    EXP: 01/09/2027"
            ],
            "bg_color": (250, 252, 255),
            "text_color": (20, 30, 45),
            "accent_color": (2, 132, 199),
            "mode": "skewed"
        },
        {
            "filename": "8_indian_namkeen_regional.png",
            "title": "MYSURU ROYAL KAJU MIXTURE",
            "lines": [
                "TRADITIONAL SOUTH INDIAN SAVORY",
                "--------------------------------------------------",
                "INGREDIENTS: Refined Wheat Flour (Maida),",
                "Clarified Butter (Ghee), Roasted Kaju (Cashew 10%),",
                "Moongphali (Groundnut), Chickpea Flour, Spices,",
                "Iodized Salt, Preservative (INS 220).",
                "--------------------------------------------------",
                "ALLERGY ADVICE: Contains Wheat, Milk, Cashew, Peanut.",
                "MFD: 05/09/2026    EXP: 05/03/2027"
            ],
            "bg_color": (255, 251, 242),
            "text_color": (30, 25, 20),
            "accent_color": (180, 83, 9),
            "mode": "clean"
        },
        {
            "filename": "9_uneven_shadow_egg_mustard.png",
            "title": "CLASSIC DELI MAYO & TAHINI DIP",
            "lines": [
                "CHILLED GOURMET SPREAD",
                "--------------------------------------------------",
                "INGREDIENTS: Cold-Pressed Canola Oil, Water,",
                "Pasteurized Liquid Egg Yolk, Ovalbumin,",
                "Tahini (Sesame Paste), Mustard Flour, Vinegar,",
                "Lemon Juice Concentrate, Sea Salt.",
                "--------------------------------------------------",
                "CONTAINS: Eggs, Sesame, Mustard.",
                "PKD: 20/10/2026    USE BY: 20/04/2027"
            ],
            "bg_color": (252, 252, 252),
            "text_color": (25, 25, 25),
            "accent_color": (15, 118, 110),
            "mode": "shadow"
        },
        {
            "filename": "10_cropped_partial_label.png",
            "title": "PARTIAL TORN PACKAGE",
            "lines": [
                "...dients: Sugar, Veg...",
                "...contains...",
                "Batch 19"
            ],
            "bg_color": (244, 244, 246),
            "text_color": (55, 55, 55),
            "accent_color": (100, 116, 139),
            "mode": "partial"
        },
        {
            "filename": "11_low_contrast_tilted_casein.png",
            "title": "VELVET PROTEIN SHAKE MIX",
            "lines": [
                "LOW-CONTRAST TILTED FOIL LABEL",
                "--------------------------------------------------",
                "INGREDIENTS: Maltodextrin, Sodium Caseinate,",
                "Hydrolyzed Whey Isolate, Soya Lecithin, Cocoa,",
                "Guar Gum, Sucralose, Natural Flavouring.",
                "--------------------------------------------------",
                "MFD: 05/07/2026    EXP: 05/07/2027"
            ],
            "bg_color": (195, 198, 204),
            "text_color": (95, 98, 105),
            "accent_color": (120, 125, 135),
            "mode": "low_contrast_tilted"
        },
        {
            "filename": "12_seafood_broth_fuzzy_ocr.png",
            "title": "BANGKOK SPICY TOM YUM SOUP BASE",
            "lines": [
                "AUTHENTIC THAI FLAVOUR CONCENTRATE",
                "--------------------------------------------------",
                "INGREDIENTS: Water, Lemongrass, Galangal,",
                "Chili Paste, Dried Shrimp Powder, Fish Sauce",
                "(Anchovy Extract, Salt), Soyabean Oil, Sugar.",
                "--------------------------------------------------",
                "CONTAINS: Crustaceans, Fish, Soy.",
                "PKD: 12/06/2026    BEST BEFORE: 12/06/2027"
            ],
            "bg_color": (253, 250, 244),
            "text_color": (25, 25, 25),
            "accent_color": (185, 28, 28),
            "mode": "clean_small"
        }
    ]

    for item in labels:
        img = Image.new("RGB", (880, 560), color=item["bg_color"])
        draw = ImageDraw.Draw(img)
        accent = item["accent_color"]
        txt_col = item["text_color"]

        draw.rectangle([(20, 20), (860, 540)], outline=accent, width=4)
        draw.rectangle([(28, 28), (852, 88)], fill=accent)
        draw.text((48, 44), item["title"], fill=(255, 255, 255), font=bold_24)

        y = 112
        for line in item["lines"]:
            if item["mode"] == "dark_wrapper":
                col = txt_col
            elif "INGREDIENTS:" in line or "CONTAINS:" in line or "ALLERGY ADVICE:" in line:
                col = (165, 25, 25)
            elif "EXP:" in line or "BEST BEFORE:" in line or "USE BY:" in line:
                col = (15, 75, 165)
            elif "---" in line:
                col = (180, 180, 180)
            else:
                col = txt_col

            font_use = reg_16 if len(line) > 54 else reg_18
            draw.text((48, y), line, fill=col, font=font_use)
            y += 33

        mode = item["mode"]
        if mode == "blur":
            img = img.filter(ImageFilter.GaussianBlur(radius=6.2))
            arr = np.array(img).astype(np.float32)
            arr = arr * 0.45 + 115
            rng = np.random.default_rng(42)
            noise = rng.normal(0, 12, arr.shape)
            arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
            img = Image.fromarray(arr)
        elif mode == "skewed":
            # Rotate label by -10 degrees onto a warm tabletop background
            cv_arr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
            h, w = cv_arr.shape[:2]
            mat = cv2.getRotationMatrix2D((w // 2, h // 2), -9.5, 0.92)
            rotated = cv2.warpAffine(cv_arr, mat, (w, h), flags=cv2.INTER_CUBIC, borderValue=(225, 222, 215))
            img = Image.fromarray(cv2.cvtColor(rotated, cv2.COLOR_BGR2RGB))
        elif mode == "shadow":
            # Simulate harsh diagonal supermarket shadow across the label
            arr = np.array(img).astype(np.float32)
            h, w = arr.shape[:2]
            xs = np.linspace(1.0, 0.42, w)[None, :, None]
            ys = np.linspace(1.0, 0.65, h)[:, None, None]
            arr = np.clip(arr * (xs * 0.75 + ys * 0.25), 0, 255).astype(np.uint8)
            img = Image.fromarray(arr)
        elif mode == "partial":
            # Crop and slightly blur to simulate incomplete/torn label capture
            img = img.crop((0, 0, 460, 260)).filter(ImageFilter.GaussianBlur(radius=2.2))
        elif mode == "low_contrast_tilted":
            # Low contrast + -14 deg camera tilt + slight compression/downscale
            cv_arr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
            h, w = cv_arr.shape[:2]
            mat = cv2.getRotationMatrix2D((w // 2, h // 2), -14.0, 0.88)
            rotated = cv2.warpAffine(cv_arr, mat, (w, h), flags=cv2.INTER_CUBIC, borderValue=(195, 198, 204))
            small = cv2.resize(rotated, (520, 330), interpolation=cv2.INTER_AREA)
            img = Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        elif mode == "clean_small":
            # Simulate smaller packaging snapshot
            img = img.resize((620, 395), Image.Resampling.LANCZOS)

        filepath = os.path.join(output_dir, item["filename"])
        img.save(filepath, quality=95)
        print(f"Generated sample label: {filepath}")

    # Also generate sample EAN-13 barcode images for Tab 2 testing
    barcode_dir = Path(output_dir).parent / "sample_barcodes"
    barcode_dir.mkdir(parents=True, exist_ok=True)
    for code, fname in [
        ("3017620422003", "nutella_3017620422003.png"),
        ("5000159461122", "snickers_5000159461122.png"),
        ("8901063019126", "britannia_goodday_8901063019126.png")
    ]:
        bc_img = BarcodeService.generate_ean13_image(code)
        if bc_img is not None:
            cv2.imwrite(str(barcode_dir / fname), bc_img)


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(__file__), "..", "data", "sample_labels")
    create_sample_labels(out)
