"""
Automated Diagnostic PDF Report Generator (with Embedded Annotated Evidence Image)
Seshadripuram Institute of Technology, Mysuru - AIML Miniproject (BCS586)
"""

import io
import html
from datetime import datetime
from typing import Dict, Any, Optional
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable, Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle


class ReportGenerator:
    """
    Generates downloadable PDF audit reports containing scan metadata,
    annotated label evidence image, matched allergen rules, precautionary notices,
    expiry inspection, and safety disclaimers.
    """

    @staticmethod
    def _pil_to_rl_image(pil_img: Image.Image, max_w: float = 460.0, max_h: float = 220.0) -> Optional[RLImage]:
        try:
            buf = io.BytesIO()
            pil_img.convert("RGB").save(buf, format="PNG")
            buf.seek(0)
            w, h = pil_img.size
            if w <= 0 or h <= 0:
                return None
            scale = min(max_w / w, max_h / h, 1.0)
            return RLImage(buf, width=w * scale, height=h * scale)
        except Exception:
            return None

    @classmethod
    def generate_pdf(
        cls,
        analysis_result: Dict[str, Any],
        ocr_stats: Optional[Dict[str, Any]] = None,
        quality_stats: Optional[Dict[str, Any]] = None,
        date_stats: Optional[Dict[str, Any]] = None,
        product_label_name: str = "Packaged Food Scan",
        engine_type: str = "Local Rule-Based + Fuzzy OCR Engine",
        evidence_pil_image: Optional[Image.Image] = None
    ) -> bytes:
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=letter,
            rightMargin=36,
            leftMargin=36,
            topMargin=32,
            bottomMargin=32
        )

        styles = getSampleStyleSheet()
        normal = styles["Normal"]
        title_style = ParagraphStyle(
            "ReportTitle", parent=styles["Heading1"],
            fontSize=18, leading=22, textColor=colors.HexColor("#0F172A"), spaceAfter=2
        )
        sub_style = ParagraphStyle(
            "ReportSub", parent=styles["Normal"],
            fontSize=9.5, textColor=colors.HexColor("#475569"), spaceAfter=10
        )

        elements = [
            Paragraph("Smart Product Label &amp; Allergen Checker", title_style),
            Paragraph(
                "Label Interpretation Audit Report | Dept. of AI &amp; ML, SIT Mysuru (VTU BCS586)",
                sub_style
            ),
            HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#2563EB"), spaceAfter=12)
        ]

        verdict = analysis_result.get("verdict", "UNKNOWN")
        verdict_map = {
            "POTENTIAL_ALLERGEN_DETECTED": ("#DC2626", "POTENTIAL ALLERGEN DETECTED"),
            "UNABLE_TO_VERIFY": ("#D97706", "UNABLE TO VERIFY (MANUAL CHECK REQUIRED)"),
            "CROSS_CONTAMINATION_RISK": ("#EA580C", "PRECAUTIONARY / CROSS-CONTAMINATION NOTICE"),
            "NO_MATCH_IN_EXTRACTED_TEXT": ("#059669", "NO MATCH IN EXTRACTED TEXT")
        }
        v_hex, v_title = verdict_map.get(verdict, ("#334155", verdict))

        ocr_conf = f"{ocr_stats.get('avg_confidence')}%" if ocr_stats and ocr_stats.get("avg_confidence") is not None else "N/A"
        qual_score = f"{quality_stats.get('score')}/100 ({quality_stats.get('status')})" if quality_stats and quality_stats.get("score") is not None else "N/A"
        expiry_val = (date_stats.get("expiry_date") if date_stats else None) or "Not Visible"
        shelf_status = (date_stats.get("status_message") if date_stats else None) or "No date extracted"

        scan_meta = [
            [Paragraph("<b>Product / Label:</b>", normal), Paragraph(html.escape(product_label_name), normal)],
            [Paragraph("<b>Timestamp:</b>", normal), Paragraph(datetime.now().strftime("%d-%b-%Y %H:%M:%S"), normal)],
            [Paragraph("<b>Verification Engine:</b>", normal), Paragraph(html.escape(engine_type), normal)],
            [Paragraph("<b>Verdict:</b>", normal), Paragraph(f"<b><font color='{v_hex}'>{v_title}</font></b>", normal)],
            [Paragraph("<b>Summary:</b>", normal), Paragraph(html.escape(analysis_result.get("summary", "")), normal)],
            [Paragraph("<b>OCR &amp; Image Quality:</b>", normal), Paragraph(f"Mean OCR Conf: {ocr_conf} | Image Score: {qual_score}", normal)],
            [Paragraph("<b>Expiry Inspection:</b>", normal), Paragraph(f"{html.escape(str(expiry_val))} — {html.escape(str(shelf_status))}", normal)],
        ]

        t_meta = Table(scan_meta, colWidths=[145, 395])
        t_meta.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
            ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#CBD5E1")),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        elements.append(t_meta)
        elements.append(Spacer(1, 12))

        if evidence_pil_image is not None:
            rl_img = cls._pil_to_rl_image(evidence_pil_image)
            if rl_img is not None:
                elements.append(Paragraph("<b>Visual Evidence Overlay (Red: Matched Allergen | Amber: Low Confidence | Blue: Date):</b>", styles["Heading4"]))
                elements.append(rl_img)
                elements.append(Spacer(1, 12))

        elements.append(Paragraph("<b>Matched Allergen Evidence:</b>", styles["Heading3"]))
        matches = analysis_result.get("matches", [])
        if matches:
            rows = [["Category", "Matched Text", "Rule Tier", "Evidence Snippet"]]
            for m in matches:
                rows.append([
                    Paragraph(f"<b>{html.escape(m.get('category_name', ''))}</b>", normal),
                    Paragraph(html.escape(m.get("matched_term", "")), normal),
                    Paragraph(html.escape(m.get("match_type", "")), normal),
                    Paragraph(f"<i>\"{html.escape(m.get('evidence_context', ''))}\"</i>", normal)
                ])
            t_matches = Table(rows, colWidths=[115, 115, 105, 205])
            t_matches.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#FEE2E2")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#991B1B")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#FCA5A5")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]))
            elements.append(t_matches)
        else:
            elements.append(Paragraph("<i>No direct allergen synonym matched in extracted ingredient text.</i>", normal))

        elements.append(Spacer(1, 10))

        prec = analysis_result.get("precautionary", [])
        if prec:
            elements.append(Paragraph("<b>Precautionary / Cross-Contamination Statements:</b>", styles["Heading3"]))
            prec_rows = [["Statement on Packaging", "Assessment"]]
            for p in prec:
                prec_rows.append([
                    Paragraph(f"<i>\"{html.escape(p.get('phrase', ''))}\"</i>", normal),
                    Paragraph(html.escape(p.get("note", "")), normal)
                ])
            t_prec = Table(prec_rows, colWidths=[300, 240])
            t_prec.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#FEF3C7")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#FCD34D")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]))
            elements.append(t_prec)
            elements.append(Spacer(1, 10))

        if analysis_result.get("uncertainty_reasons"):
            elements.append(Paragraph("<b>Verification Uncertainty Factors:</b>", styles["Heading4"]))
            for r in analysis_result["uncertainty_reasons"]:
                elements.append(Paragraph(f"• {html.escape(r)}", normal))
            elements.append(Spacer(1, 10))

        extracted = (analysis_result.get("zones") or {}).get("cleaned_text") or ""
        if extracted:
            elements.append(Paragraph("<b>Extracted Label Text:</b>", styles["Heading4"]))
            elements.append(Paragraph(f"<font size='8'>{html.escape(extracted[:1400])}</font>", normal))
            elements.append(Spacer(1, 10))

        disclaimer = (
            "<b>SAFETY &amp; SCOPE NOTICE (BCS586):</b> This software supports careful food label reading by highlighting "
            "matched terms and flagging uncertain OCR results. It does NOT provide medical advice and does NOT guarantee "
            "that a product is safe or free from allergens. Always inspect the physical package directly."
        )
        elements.append(HRFlowable(width="100%", thickness=0.75, color=colors.HexColor("#CBD5E1"), spaceAfter=6))
        elements.append(Paragraph(f"<font size='8' color='#475569'>{disclaimer}</font>", normal))

        doc.build(elements)
        buffer.seek(0)
        return buffer.getvalue()
