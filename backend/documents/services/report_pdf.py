"""PDF export for validated financial report drafts."""

from __future__ import annotations

import html
import re
import time
from pathlib import Path
from typing import Iterable

from django.conf import settings
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from docx import Document as WordDocument
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


REPORTS_DIR = Path(settings.BASE_DIR).parent / "data" / "generated_reports"
CHARTS_DIR = Path(settings.BASE_DIR).parent / "data" / "charts"

_IMAGE_RE = re.compile(r"!\[[^\]]*]\(([^)]+)\)")
_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_TABLE_SEPARATOR_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$")


def _inline_markup(text: str) -> str:
    value = html.escape(text or "")
    value = _LINK_RE.sub(r"\1", value)
    value = _BOLD_RE.sub(r"<b>\1</b>", value)
    return value.replace("\n", "<br/>")


def _chart_path(src: str) -> Path | None:
    src = (src or "").strip()
    if not src:
        return None
    if src.startswith("/api/chart-image/"):
        return CHARTS_DIR / Path(src).name
    if "api.chart-image/" in src:
        return CHARTS_DIR / Path(src).name
    path = Path(src)
    if path.is_absolute():
        return path
    return None


def _split_table_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _table_from_lines(lines: list[str], styles, width: float):
    rows = [
        [_inline_markup(cell) for cell in _split_table_row(line)]
        for line in lines
        if not _TABLE_SEPARATOR_RE.match(line)
    ]
    if not rows:
        return None
    column_count = max(len(row) for row in rows)
    normalized = [row + [""] * (column_count - len(row)) for row in rows]
    table = Table(
        [[Paragraph(cell, styles["TableCell"]) for cell in row] for row in normalized],
        colWidths=[width / column_count] * column_count,
        repeatRows=1,
        hAlign="LEFT",
    )
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4F8DF7")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F6FF")]),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D8E1F2")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return table


def _styles():
    base = getSampleStyleSheet()
    base.add(ParagraphStyle(
        name="ReportTitle",
        parent=base["Title"],
        fontName="Helvetica-Bold",
        fontSize=22,
        leading=28,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#7047EB"),
        spaceAfter=18,
    ))
    base.add(ParagraphStyle(
        name="Section",
        parent=base["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=15,
        leading=20,
        textColor=colors.HexColor("#7047EB"),
        spaceBefore=12,
        spaceAfter=8,
    ))
    base.add(ParagraphStyle(
        name="Subsection",
        parent=base["Heading3"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#4F8DF7"),
        spaceBefore=9,
        spaceAfter=5,
    ))
    base.add(ParagraphStyle(
        name="BodyTextReport",
        parent=base["BodyText"],
        fontName="Helvetica",
        fontSize=10.5,
        leading=15,
        alignment=TA_LEFT,
        textColor=colors.HexColor("#242633"),
        spaceAfter=7,
    ))
    base.add(ParagraphStyle(
        name="BulletReport",
        parent=base["BodyTextReport"],
        leftIndent=13,
        bulletIndent=2,
    ))
    base.add(ParagraphStyle(
        name="TableCell",
        parent=base["BodyText"],
        fontName="Helvetica",
        fontSize=8.3,
        leading=11,
        textColor=colors.HexColor("#242633"),
    ))
    base.add(ParagraphStyle(
        name="Caption",
        parent=base["BodyText"],
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#6f7483"),
    ))
    return base


def _draw_header(canvas, doc, title: str):
    canvas.saveState()
    width, height = A4
    y = height - 1.08 * cm
    canvas.setFont("Helvetica-Bold", 15)
    canvas.setFillColor(colors.HexColor("#171821"))
    canvas.drawString(doc.leftMargin, y, "HPS")
    hps_width = canvas.stringWidth("HPS", "Helvetica-Bold", 15)
    canvas.setFillColor(colors.HexColor("#7047eb"))
    canvas.drawString(doc.leftMargin + hps_width + 1.5, y, "/")
    canvas.setFillColor(colors.HexColor("#171821"))
    header_title = title if len(title) <= 68 else f"{title[:65].rstrip()}..."
    canvas.setFont("Helvetica-Bold", 10.5)
    canvas.drawCentredString(width / 2, y + 1, header_title)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#7b8190"))
    canvas.drawRightString(width - doc.rightMargin, y, f"Page {doc.page}")
    line_y = height - 1.45 * cm
    segment = (width - doc.leftMargin - doc.rightMargin) / 3
    for index, color in enumerate(("#7047EB", "#4F8DF7", "#74C7F5")):
        canvas.setStrokeColor(colors.HexColor(color))
        canvas.setLineWidth(1.8)
        canvas.line(doc.leftMargin + segment * index, line_y, doc.leftMargin + segment * (index + 1), line_y)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#73798A"))
    canvas.drawString(doc.leftMargin, 0.72 * cm, "HPS Financial AI Studio · Rapport fondé sur des preuves validées")
    canvas.drawRightString(width - doc.rightMargin, 0.72 * cm, f"{doc.page}")
    canvas.restoreState()


def _draw_cover(canvas, doc, title: str):
    canvas.saveState()
    width, height = A4
    canvas.setFillColor(colors.HexColor("#F8FAFF"))
    canvas.rect(0, 0, width, height, stroke=0, fill=1)
    canvas.setFillColor(colors.HexColor("#7047EB"))
    canvas.rect(0, height - 0.55 * cm, width * 0.42, 0.55 * cm, stroke=0, fill=1)
    canvas.setFillColor(colors.HexColor("#4F8DF7"))
    canvas.rect(width * 0.42, height - 0.55 * cm, width * 0.33, 0.55 * cm, stroke=0, fill=1)
    canvas.setFillColor(colors.HexColor("#74C7F5"))
    canvas.rect(width * 0.75, height - 0.55 * cm, width * 0.25, 0.55 * cm, stroke=0, fill=1)
    canvas.setFont("Helvetica-Bold", 28)
    canvas.setFillColor(colors.HexColor("#171821"))
    canvas.drawString(1.7 * cm, height - 2.2 * cm, "HPS")
    logo_width = canvas.stringWidth("HPS", "Helvetica-Bold", 28)
    canvas.setFillColor(colors.HexColor("#7047EB"))
    canvas.drawString(1.7 * cm + logo_width + 2, height - 2.2 * cm, "/")
    canvas.setFont("Helvetica", 10)
    canvas.setFillColor(colors.HexColor("#73798A"))
    canvas.drawString(1.7 * cm, height - 2.75 * cm, "Financial AI Studio")
    canvas.setFillColor(colors.HexColor("#EEF2FF"))
    canvas.roundRect(1.7 * cm, 2.0 * cm, width - 3.4 * cm, 2.0 * cm, 8, stroke=0, fill=1)
    canvas.setFont("Helvetica-Bold", 9)
    canvas.setFillColor(colors.HexColor("#7047EB"))
    canvas.drawString(2.05 * cm, 3.25 * cm, "RAPPORT FINANCIER VÉRIFIÉ")
    canvas.setFont("Helvetica", 9)
    canvas.setFillColor(colors.HexColor("#73798A"))
    canvas.drawString(2.05 * cm, 2.65 * cm, time.strftime("Généré le %d/%m/%Y"))
    canvas.restoreState()


def markdown_to_flowables(markdown: str, available_width: float):
    styles = _styles()
    story = []
    lines = (markdown or "").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip():
            story.append(Spacer(1, 5))
            i += 1
            continue
        if _IMAGE_RE.search(line):
            src = _IMAGE_RE.search(line).group(1)
            path = _chart_path(src)
            if path and path.exists():
                image = Image(str(path))
                ratio = image.imageHeight / max(image.imageWidth, 1)
                image.drawWidth = min(available_width, image.imageWidth)
                image.drawHeight = image.drawWidth * ratio
                story.extend([image, Spacer(1, 8)])
            else:
                story.append(Paragraph(f"Graphique non disponible : {_inline_markup(src)}", styles["Caption"]))
            i += 1
            continue
        if line.lstrip().startswith("|"):
            table_lines = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                table_lines.append(lines[i])
                i += 1
            table = _table_from_lines(table_lines, styles, available_width)
            if table:
                story.extend([table, Spacer(1, 8)])
            continue
        if line.startswith("# "):
            story.append(Paragraph(_inline_markup(line[2:].strip()), styles["ReportTitle"]))
            i += 1
            continue
        if line.startswith("### "):
            story.append(Paragraph(_inline_markup(line[4:].strip()), styles["Subsection"]))
            i += 1
            continue
        if line.startswith("## "):
            story.append(Paragraph(_inline_markup(line[3:].strip()), styles["Section"]))
            i += 1
            continue
        if line.startswith("- "):
            story.append(Paragraph(_inline_markup(line[2:].strip()), styles["BulletReport"], bulletText="•"))
            i += 1
            continue
        if re.match(r"^\d+\.\s+", line):
            number, content = line.split(".", 1)
            story.append(Paragraph(_inline_markup(content.strip()), styles["BulletReport"], bulletText=f"{number}."))
            i += 1
            continue

        paragraph_lines = [line]
        i += 1
        while i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", "- ", "|")) and not re.match(r"^\d+\.\s+", lines[i]):
            paragraph_lines.append(lines[i].rstrip())
            i += 1
        story.append(Paragraph(_inline_markup(" ".join(paragraph_lines)), styles["BodyTextReport"]))
    return story


def export_markdown_report_to_pdf(
    markdown: str,
    *,
    title: str = "Rapport financier HPS",
    filename_prefix: str = "rapport_financier_hps",
) -> dict[str, str | int | None]:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    filename = f"{filename_prefix}_{int(time.time())}.pdf"
    output_path = REPORTS_DIR / filename
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=1.65 * cm,
        rightMargin=1.65 * cm,
        topMargin=2.2 * cm,
        bottomMargin=1.5 * cm,
        title=title,
        author="HPS Financial AI Studio",
    )
    clean_markdown = (markdown or "").strip()
    first_line = clean_markdown.splitlines()[0] if clean_markdown else ""
    if first_line.startswith("# "):
        clean_markdown = "\n".join(clean_markdown.splitlines()[1:]).lstrip()
    styles = _styles()
    story = [
        Spacer(1, 5.8 * cm),
        Paragraph(_inline_markup(title), styles["ReportTitle"]),
        Spacer(1, 0.5 * cm),
        Paragraph(
            "Analyse financière professionnelle · KPI validés · Sources traçables",
            styles["BodyTextReport"],
        ),
        PageBreak(),
    ]
    story.extend(markdown_to_flowables(clean_markdown, doc.width))
    doc.build(
        story,
        onFirstPage=lambda canvas, doc_: _draw_cover(canvas, doc_, title),
        onLaterPages=lambda canvas, doc_: _draw_header(canvas, doc_, title),
    )
    return {
        "filename": filename,
        "path": str(output_path),
        "url": f"/api/report-file?filename={filename}",
        "size_bytes": output_path.stat().st_size if output_path.exists() else None,
    }


def export_markdown_report(
    markdown: str,
    *,
    title: str = "Rapport financier HPS",
    filename_prefix: str = "rapport_financier_hps",
) -> dict[str, str | int | None]:
    """Persist the validated report without altering its Markdown structure."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    filename = f"{filename_prefix}_{int(time.time())}.md"
    output_path = REPORTS_DIR / filename
    content = (markdown or "").strip()
    if not content.startswith("# "):
        content = f"# {title}\n\n{content}"
    output_path.write_text(f"{content}\n", encoding="utf-8")
    return {
        "filename": filename,
        "path": str(output_path),
        "url": f"/api/report-file?filename={filename}",
        "size_bytes": output_path.stat().st_size,
        "format": "markdown",
    }


def _word_add_table(document: WordDocument, lines: list[str]) -> None:
    rows = [_split_table_row(line) for line in lines if not _TABLE_SEPARATOR_RE.match(line)]
    if not rows:
        return
    column_count = max(len(row) for row in rows)
    table = document.add_table(rows=len(rows), cols=column_count)
    table.style = "Table Grid"
    for row_index, row in enumerate(rows):
        for column_index in range(column_count):
            text = row[column_index] if column_index < len(row) else ""
            cell = table.cell(row_index, column_index)
            cell.text = _BOLD_RE.sub(r"\1", _LINK_RE.sub(r"\1", text))
            if row_index == 0:
                for run in cell.paragraphs[0].runs:
                    run.bold = True
                    run.font.color.rgb = RGBColor(255, 255, 255)
                shading = OxmlElement("w:shd")
                shading.set(qn("w:fill"), "4F8DF7")
                cell._tc.get_or_add_tcPr().append(shading)


def export_markdown_report_to_docx(
    markdown: str,
    *,
    title: str = "Rapport financier HPS",
    filename_prefix: str = "rapport_financier_hps",
) -> dict[str, str | int | None]:
    """Create an editable Word version using the same validated report body."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    filename = f"{filename_prefix}_{int(time.time())}.docx"
    output_path = REPORTS_DIR / filename
    document = WordDocument()
    section = document.sections[0]
    section.top_margin = Inches(0.7)
    section.bottom_margin = Inches(0.7)
    section.left_margin = Inches(0.75)
    section.right_margin = Inches(0.75)

    header = section.header.paragraphs[0]
    header.text = "HPS/    " + title
    header.runs[0].bold = True
    header.runs[0].font.color.rgb = RGBColor(112, 71, 235)

    heading = document.add_heading(title, level=0)
    heading.alignment = WD_ALIGN_PARAGRAPH.CENTER
    document.add_paragraph("Rapport financier détaillé fondé sur des preuves validées.")

    lines = (markdown or "").splitlines()
    if lines and lines[0].startswith("# "):
        lines = lines[1:]
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if not line:
            index += 1
            continue
        if line.startswith("|"):
            table_lines = []
            while index < len(lines) and lines[index].lstrip().startswith("|"):
                table_lines.append(lines[index])
                index += 1
            _word_add_table(document, table_lines)
            continue
        image_match = _IMAGE_RE.search(line)
        if image_match:
            path = _chart_path(image_match.group(1))
            if path and path.exists():
                document.add_picture(str(path), width=Inches(6.6))
            index += 1
            continue
        if line.startswith("### "):
            paragraph = document.add_heading(line[4:].strip(), level=3)
            paragraph.runs[0].font.color.rgb = RGBColor(79, 141, 247)
        elif line.startswith("## "):
            paragraph = document.add_heading(line[3:].strip(), level=2)
            paragraph.runs[0].font.color.rgb = RGBColor(112, 71, 235)
        elif line.startswith("# "):
            document.add_heading(line[2:].strip(), level=1)
        elif line.startswith("- "):
            document.add_paragraph(_BOLD_RE.sub(r"\1", line[2:]), style="List Bullet")
        elif re.match(r"^\d+\.\s+", line):
            document.add_paragraph(re.sub(r"^\d+\.\s+", "", line), style="List Number")
        else:
            paragraph = document.add_paragraph()
            paragraph.paragraph_format.space_after = Pt(6)
            paragraph.add_run(_BOLD_RE.sub(r"\1", _LINK_RE.sub(r"\1", line)))
        index += 1

    document.save(output_path)
    return {
        "filename": filename,
        "path": str(output_path),
        "url": f"/api/report-file?filename={filename}",
        "size_bytes": output_path.stat().st_size if output_path.exists() else None,
        "format": "word",
    }
