"""
Automated Diagnostic PDF Report Generator (SafeEATS)
"""

import io
import html
from datetime import datetime
from typing import Dict, Any, Optional
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    HRFlowable,
    KeepTogether,
    Image as RLImage,
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle


class ReportGenerator:
    """
    Generates clean, concise PDF allergen screening reports containing
    verdict summary, matched allergen evidence, precautionary notices,
    optional label evidence image, extracted text, and safety notice.
    """

    @staticmethod
    def _pil_to_rl_image(
        pil_img: Image.Image, max_w: float = 420.0, max_h: float = 155.0
    ) -> Optional[RLImage]:
        try:
            buf = io.BytesIO()
            pil_img.convert("RGB").save(buf, format="PNG")
            buf.seek(0)
            w, h = pil_img.size
            if w <= 0 or h <= 0:
                return None
            scale = min(max_w / w, max_h / h, 1.0)
            img = RLImage(buf, width=w * scale, height=h * scale)
            img.hAlign = "CENTER"
            return img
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
        engine_type: str = "SafeEATS Allergen Screener",
        evidence_pil_image: Optional[Image.Image] = None,
    ) -> bytes:
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=letter,
            rightMargin=36,
            leftMargin=36,
            topMargin=28,
            bottomMargin=28,
            title="SafeEATS Allergen Screening Report",
        )

        styles = getSampleStyleSheet()
        normal = ParagraphStyle(
            "CleanNormal",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9,
            leading=12.5,
            textColor=colors.HexColor("#1E293B"),
        )
        muted_style = ParagraphStyle(
            "CleanMuted",
            parent=normal,
            fontSize=8.5,
            leading=11.5,
            textColor=colors.HexColor("#64748B"),
        )
        section_style = ParagraphStyle(
            "SectionHeading",
            parent=styles["Heading3"],
            fontName="Helvetica-Bold",
            fontSize=10,
            leading=13,
            textColor=colors.HexColor("#0F172A"),
            spaceBefore=2,
            spaceAfter=5,
        )
        title_style = ParagraphStyle(
            "ReportTitle",
            parent=styles["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=16,
            leading=20,
            textColor=colors.HexColor("#0F172A"),
            spaceAfter=1,
        )
        sub_style = ParagraphStyle(
            "ReportSub",
            parent=normal,
            fontSize=8.5,
            leading=11,
            textColor=colors.HexColor("#64748B"),
        )
        right_meta_style = ParagraphStyle(
            "RightMeta",
            parent=sub_style,
            alignment=2,  # TA_RIGHT
        )

        timestamp_str = datetime.now().strftime("%d %b %Y, %H:%M")

        header_table = Table(
            [
                [
                    Paragraph("SafeEATS — Allergen Screening Report", title_style),
                    Paragraph(f"Generated {timestamp_str}", right_meta_style),
                ],
                [
                    Paragraph("Automated Ingredient &amp; Label Screening Summary", sub_style),
                    "",
                ],
            ],
            colWidths=[370, 170],
        )
        header_table.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 0),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                    ("TOPPADDING", (0, 0), (-1, -1), 0),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ]
            )
        )

        elements = [
            header_table,
            Spacer(1, 4),
            HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#0F172A"), spaceAfter=10),
        ]

        verdict = analysis_result.get("verdict", "UNKNOWN")
        verdict_map = {
            "POTENTIAL_ALLERGEN_DETECTED": (
                "#DC2626",
                "#FEF2F2",
                "#FECACA",
                "POTENTIAL ALLERGEN DETECTED",
            ),
            "UNABLE_TO_VERIFY": (
                "#B45309",
                "#FFFBEB",
                "#FDE68A",
                "UNABLE TO VERIFY — MANUAL CHECK REQUIRED",
            ),
            "CROSS_CONTAMINATION_RISK": (
                "#C2410C",
                "#FFF7ED",
                "#FED7AA",
                "PRECAUTIONARY / CROSS-CONTAMINATION NOTICE",
            ),
            "NO_MATCH_IN_EXTRACTED_TEXT": (
                "#047857",
                "#ECFDF5",
                "#A7F3D0",
                "NO MATCH IN EXTRACTED TEXT",
            ),
        }
        v_hex, v_bg, v_border, v_title = verdict_map.get(
            verdict, ("#334155", "#F8FAFC", "#CBD5E1", verdict)
        )
        summary_text = html.escape(analysis_result.get("summary", "") or "")

        verdict_banner = Table(
            [
                [
                    Paragraph(
                        f"<b><font size='10.5' color='{v_hex}'>{v_title}</font></b>"
                        + (f"<br/><font size='9' color='#334155'>{summary_text}</font>" if summary_text else ""),
                        normal,
                    )
                ]
            ],
            colWidths=[540],
        )
        verdict_banner.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(v_bg)),
                    ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor(v_border)),
                    ("LINEBEFORE", (0, 0), (0, -1), 3.5, colors.HexColor(v_hex)),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                    ("TOPPADDING", (0, 0), (-1, -1), 8),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        elements.append(verdict_banner)
        elements.append(Spacer(1, 8))

        # Only include essential product metadata (skip internal engine/OCR telemetry)
        meta_rows = [
            [
                Paragraph("<b>Product</b>", muted_style),
                Paragraph(html.escape(product_label_name or "Packaged Food Scan"), normal),
            ]
        ]
        expiry_val = date_stats.get("expiry_date") if date_stats else None
        if expiry_val:
            shelf_status = (date_stats.get("status_message") if date_stats else None) or ""
            expiry_display = html.escape(str(expiry_val))
            if shelf_status:
                expiry_display = f"{expiry_display} — {html.escape(str(shelf_status))}"
            meta_rows.append(
                [
                    Paragraph("<b>Expiry Date</b>", muted_style),
                    Paragraph(expiry_display, normal),
                ]
            )

        t_meta = Table(meta_rows, colWidths=[95, 445])
        t_meta.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
                    ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#E2E8F0")),
                    ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        elements.append(t_meta)
        elements.append(Spacer(1, 10))

        # Matched Allergens
        matches = analysis_result.get("matches", [])
        match_block = [Paragraph("Matched Allergens", section_style)]
        if matches:
            rows = [
                [
                    Paragraph("<b>Allergen</b>", normal),
                    Paragraph("<b>Matched Term</b>", normal),
                    Paragraph("<b>Label Context</b>", normal),
                ]
            ]
            for m in matches:
                rows.append(
                    [
                        Paragraph(f"<b>{html.escape(m.get('category_name', ''))}</b>", normal),
                        Paragraph(html.escape(m.get("matched_term", "")), normal),
                        Paragraph(
                            f"<i>\"{html.escape(m.get('evidence_context', ''))}\"</i>",
                            muted_style,
                        ),
                    ]
                )
            t_matches = Table(rows, colWidths=[125, 130, 285], repeatRows=1)
            t_matches.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#FEF2F2")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#991B1B")),
                        ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#FECACA")),
                        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#FEE2E2")),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 8),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                        ("TOPPADDING", (0, 0), (-1, -1), 5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ]
                )
            )
            match_block.append(t_matches)
        else:
            match_block.append(
                Paragraph(
                    "<i>No monitored allergens matched in the extracted ingredient text.</i>",
                    muted_style,
                )
            )
        elements.append(KeepTogether(match_block))
        elements.append(Spacer(1, 9))

        # Precautionary / Cross-Contamination Statements
        prec = analysis_result.get("precautionary", [])
        if prec:
            prec_rows = [
                [
                    Paragraph("<b>Packaging Statement</b>", normal),
                    Paragraph("<b>Assessment</b>", normal),
                ]
            ]
            for p in prec:
                prec_rows.append(
                    [
                        Paragraph(f"<i>\"{html.escape(p.get('phrase', ''))}\"</i>", normal),
                        Paragraph(html.escape(p.get("note", "")), muted_style),
                    ]
                )
            t_prec = Table(prec_rows, colWidths=[285, 255], repeatRows=1)
            t_prec.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#FFFBEB")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#92400E")),
                        ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#FDE68A")),
                        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#FEF3C7")),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 8),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                        ("TOPPADDING", (0, 0), (-1, -1), 5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ]
                )
            )
            elements.append(
                KeepTogether(
                    [
                        Paragraph("Precautionary / Cross-Contamination Notices", section_style),
                        t_prec,
                    ]
                )
            )
            elements.append(Spacer(1, 9))

        # Verification Uncertainty Factors (only when present)
        uncertainty_reasons = analysis_result.get("uncertainty_reasons") or []
        if uncertainty_reasons:
            unc_block = [Paragraph("Verification Notes", section_style)]
            for r in uncertainty_reasons:
                unc_block.append(Paragraph(f"• {html.escape(r)}", muted_style))
            elements.append(KeepTogether(unc_block))
            elements.append(Spacer(1, 9))

        # Compact Scanned Label Evidence (only when image is provided)
        if evidence_pil_image is not None:
            rl_img = cls._pil_to_rl_image(evidence_pil_image, max_w=420.0, max_h=155.0)
            if rl_img is not None:
                elements.append(
                    KeepTogether(
                        [
                            Paragraph("Scanned Label Evidence", section_style),
                            rl_img,
                        ]
                    )
                )
                elements.append(Spacer(1, 9))

        # Extracted Ingredient Text
        extracted = ((analysis_result.get("zones") or {}).get("cleaned_text") or "").strip()
        if extracted:
            snippet = extracted[:1100] + ("..." if len(extracted) > 1100 else "")
            text_box = Table(
                [
                    [
                        Paragraph(
                            f"<font name='Courier' size='7.8' color='#334155'>{html.escape(snippet)}</font>",
                            ParagraphStyle(
                                "ExtractedBox",
                                parent=normal,
                                fontName="Courier",
                                fontSize=7.8,
                                leading=10.5,
                            ),
                        )
                    ]
                ],
                colWidths=[540],
            )
            text_box.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
                        ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#E2E8F0")),
                        ("LEFTPADDING", (0, 0), (-1, -1), 8),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                        ("TOPPADDING", (0, 0), (-1, -1), 6),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ]
                )
            )
            elements.append(
                KeepTogether(
                    [
                        Paragraph("Extracted Ingredient Text", section_style),
                        text_box,
                    ]
                )
            )
            elements.append(Spacer(1, 10))

        # Concise Safety Notice
        disclaimer = (
            "<b>Safety Notice:</b> SafeEATS supports careful food label reading by highlighting matched "
            "terms and flagging uncertain text. It does not provide medical advice and does not guarantee "
            "a product is allergen-free. Always verify the physical package directly."
        )
        elements.append(
            KeepTogether(
                [
                    HRFlowable(width="100%", thickness=0.75, color=colors.HexColor("#E2E8F0"), spaceAfter=5),
                    Paragraph(f"<font size='7.8' color='#64748B'>{disclaimer}</font>", muted_style),
                ]
            )
        )

        doc.build(elements)
        buffer.seek(0)
        return buffer.getvalue()
