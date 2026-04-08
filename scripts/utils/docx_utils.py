"""
Word document utilities for sedentary behavior model evaluation.
"""

import os
from pathlib import Path
from docx import Document
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from docx.shared import Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH


def make_border_element(side, style="none", size="4", color="000000"):
    border = OxmlElement(f"w:{side}")
    border.set(qn("w:val"), style)
    if style != "none":
        border.set(qn("w:sz"), size)
        border.set(qn("w:color"), color)
    return border


def set_cell_borders(cell, top=False, bottom=False):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    # remove existing tcBorders if present
    for existing in tcPr.findall(qn("w:tcBorders")):
        tcPr.remove(existing)
    tcBorders = OxmlElement("w:tcBorders")
    for side in ["top", "left", "bottom", "right", "insideH", "insideV"]:
        if side == "top" and top:
            tcBorders.append(make_border_element(side, "single"))
        elif side == "bottom" and bottom:
            tcBorders.append(make_border_element(side, "single"))
        else:
            tcBorders.append(make_border_element(side, "none"))
    tcPr.append(tcBorders)


def set_cell_white(cell):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    for existing in tcPr.findall(qn("w:shd")):
        tcPr.remove(existing)
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), "FFFFFF")
    tcPr.append(shd)


def write_cell(cell, text, bold=False, font_size=10, center=False):
    # clear existing text
    cell.text = ""
    para = cell.paragraphs[0]
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.LEFT
    run = para.add_run("" if text is None else str(text))
    run.bold = bold
    run.font.size = Pt(font_size)
    run.font.color.rgb = RGBColor(0, 0, 0)


def export_dataframes_to_docx(
    dataframes,
    filename,
    titles=None,
    subtitles=None,
    row_label_col=None,
    table_style="TableNormal",
):
    # Export a list of DataFrames to a single Word document.
    os.makedirs(Path(filename).parent, exist_ok=True)

    n = len(dataframes)
    if titles is None:
        titles = [f"Table {i+1}" for i in range(n)]
    if subtitles is None:
        subtitles = ["" for _ in range(n)]

    doc = Document()

    for _, (df, title, subtitle) in enumerate(zip(dataframes, titles, subtitles)):
        display_df = df.copy()

        if row_label_col and row_label_col in display_df.columns:
            display_df = display_df.set_index(row_label_col)

        index_name = display_df.index.name or ""
        left_header = index_name if index_name != "" else " "

        title_para = doc.add_paragraph()
        title_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        title_run = title_para.add_run(title)
        title_run.bold = True
        title_run.font.size = Pt(14)

        if subtitle:
            subtitle_para = doc.add_paragraph()
            subtitle_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            subtitle_run = subtitle_para.add_run(subtitle)
            subtitle_run.font.size = Pt(10)

        if hasattr(display_df.columns, "nlevels") and display_df.columns.nlevels > 1:
            col_headers = [
                " | ".join(map(str, col)).strip() for col in display_df.columns
            ]
        else:
            col_headers = [str(c) for c in display_df.columns]

        n_cols = 1 + len(col_headers)
        table = doc.add_table(rows=0, cols=n_cols)
        table.style = table_style

        hdr = table.add_row()
        write_cell(hdr.cells[0], left_header, bold=True, center=True)
        for i, ch in enumerate(col_headers):
            write_cell(hdr.cells[i + 1], ch, bold=True, center=True)

        for cell in hdr.cells:
            set_cell_white(cell)
            set_cell_borders(cell, top=True, bottom=True)

        for idx, row in display_df.iterrows():
            data_row = table.add_row()
            write_cell(data_row.cells[0], idx, bold=True)  # left label
            for i, col in enumerate(display_df.columns):
                write_cell(data_row.cells[i + 1], row[col], center=True)
            for cell in data_row.cells:
                set_cell_white(cell)
                set_cell_borders(cell)

        for cell in table.rows[-1].cells:
            set_cell_borders(cell, bottom=True)

        doc.add_paragraph()  # spacing between tables

    doc.save(filename)


def format_value(mean, std, format_style):
    """Format mean and std as a string based on format_style"""
    if format_style == "plusminus":
        return f"{mean:.3f} \u00b1 {std:.3f}"
    else:
        return f"{mean:.3f} ({std:.3f})"
