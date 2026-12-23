"""Word 文档工具层：Oxford 学术报告体例所需的脚注、目录域、页码与三线表。

python-docx 不直接支持脚注，这里用 OOXML 组装 `word/footnotes.xml` part 并在
正文插入 `w:footnoteReference`；目录 / 图表清单用 Word 域（TOC / SEQ），
构建完成后由 Word COM 更新域并导出 PDF 供质检。
"""
from __future__ import annotations

import re
from pathlib import Path
from xml.sax.saxutils import escape

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import CONTENT_TYPE as CT, RELATIONSHIP_TYPE as RT
from docx.opc.packuri import PackURI
from docx.opc.part import Part
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

OXFORD_BLUE = RGBColor(0x00, 0x21, 0x47)
DARK = RGBColor(0x19, 0x19, 0x19)
GRAY = RGBColor(0x59, 0x59, 0x59)
LATIN = "Times New Roman"
EAST = "宋体"
EAST_HEAD = "黑体"

CN_NUM = {1: "一", 2: "二", 3: "三", 4: "四", 5: "五", 6: "六", 7: "七", 8: "八", 9: "九", 10: "十"}


def _set_font(target, latin=LATIN, east=EAST, size=12, bold=None, italic=None, color=None):
    """同时设置西文与中文字体；target 可为 run 或 style。"""
    font = target.font
    font.name = latin
    if size is not None:
        font.size = Pt(size)
    if bold is not None:
        font.bold = bold
    if italic is not None:
        font.italic = italic
    if color is not None:
        font.color.rgb = color
    rpr = target.element.get_or_add_rPr() if hasattr(target, "element") else target._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), latin)
    rfonts.set(qn("w:hAnsi"), latin)
    rfonts.set(qn("w:eastAsia"), east)
    rfonts.set(qn("w:cs"), latin)


def _run_font(run, latin=LATIN, east=EAST, size=12, bold=None, italic=None, color=None):
    run.font.name = latin
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic
    if color is not None:
        run.font.color.rgb = color
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), latin)
    rfonts.set(qn("w:hAnsi"), latin)
    rfonts.set(qn("w:eastAsia"), east)
    rfonts.set(qn("w:cs"), latin)


def _add_field(paragraph, instr: str, placeholder: str = "", latin=LATIN, east=EAST, size=12,
               bold=False, color=None):
    """向段落插入一个 Word 域（begin / instrText / separate / result / end）。"""
    def _run():
        r = OxmlElement("w:r")
        rpr = OxmlElement("w:rPr")
        rfonts = OxmlElement("w:rFonts")
        rfonts.set(qn("w:ascii"), latin)
        rfonts.set(qn("w:hAnsi"), latin)
        rfonts.set(qn("w:eastAsia"), east)
        rpr.append(rfonts)
        sz = OxmlElement("w:sz"); sz.set(qn("w:val"), str(int(size * 2)))
        rpr.append(sz)
        szcs = OxmlElement("w:szCs"); szcs.set(qn("w:val"), str(int(size * 2)))
        rpr.append(szcs)
        if bold:
            rpr.append(OxmlElement("w:b"))
        if color is not None:
            c = OxmlElement("w:color"); c.set(qn("w:val"), str(color))
            rpr.append(c)
        r.append(rpr)
        return r

    r1 = _run()
    fc1 = OxmlElement("w:fldChar"); fc1.set(qn("w:fldCharType"), "begin"); r1.append(fc1)
    paragraph._p.append(r1)

    r2 = _run()
    it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = f" {instr} "
    r2.append(it)
    paragraph._p.append(r2)

    r3 = _run()
    fc2 = OxmlElement("w:fldChar"); fc2.set(qn("w:fldCharType"), "separate"); r3.append(fc2)
    paragraph._p.append(r3)

    r4 = _run()
    t = OxmlElement("w:t"); t.set(qn("xml:space"), "preserve"); t.text = placeholder
    r4.append(t)
    paragraph._p.append(r4)

    r5 = _run()
    fc3 = OxmlElement("w:fldChar"); fc3.set(qn("w:fldCharType"), "end"); r5.append(fc3)
    paragraph._p.append(r5)


def _set_cell_borders(cell, **kwargs):
    """设置单元格边框；kwargs: top/bottom/left/right = (sz, color) 或 None=清除。"""
    tcPr = cell._tc.get_or_add_tcPr()
    borders = tcPr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tcPr.append(borders)
    for edge in ("top", "left", "bottom", "right"):
        if edge not in kwargs:
            continue
        spec = kwargs[edge]
        el = borders.find(qn(f"w:{edge}"))
        if el is None:
            el = OxmlElement(f"w:{edge}")
            borders.append(el)
        if spec is None:
            el.set(qn("w:val"), "nil")
        else:
            sz, color = spec
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), color)


def _set_cell_text(cell, text, size=9.5, bold=False, align="center", color=DARK,
                   latin=LATIN, east=EAST):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = {"left": WD_ALIGN_PARAGRAPH.LEFT, "center": WD_ALIGN_PARAGRAPH.CENTER,
                   "right": WD_ALIGN_PARAGRAPH.RIGHT, "justify": WD_ALIGN_PARAGRAPH.JUSTIFY}[align]
    pf = p.paragraph_format
    pf.space_before = Pt(1.5)
    pf.space_after = Pt(1.5)
    pf.line_spacing = 1.0
    pf.first_line_indent = Pt(0)
    r = p.add_run(str(text))
    _run_font(r, latin=latin, east=east, size=size, bold=bold, color=color)
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER


class OxfordDoc:
    """Oxford 体例 Word 文档构建器。"""

    def __init__(self, citations: dict | None = None, title="", subject=""):
        self.doc = Document()
        self.citations = citations or {}
        self._used_cites = set()
        self._footnotes: list[str] = []
        self._table_no = 0
        self._figure_no = 0
        self._setup_page(self.doc.sections[0])
        self._setup_styles()
        self.doc.core_properties.title = title
        self.doc.core_properties.subject = subject
        self.doc.core_properties.author = "项目组"
        # 封面：删除初始空段落
        for p in list(self.doc.paragraphs):
            if not p.text.strip():
                p._element.getparent().remove(p._element)

    # ------------------------------------------------------------------ 页面与样式
    def _setup_page(self, section):
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
        section.left_margin = Cm(2.54)
        section.right_margin = Cm(2.54)
        section.top_margin = Cm(2.54)
        section.bottom_margin = Cm(2.54)
        section.header_distance = Cm(1.25)
        section.footer_distance = Cm(1.25)

    def _setup_styles(self):
        styles = self.doc.styles
        # Normal
        normal = styles["Normal"]
        _set_font(normal, LATIN, EAST, 12, color=DARK)
        pf = normal.paragraph_format
        pf.line_spacing = 1.5
        pf.space_before = Pt(0)
        pf.space_after = Pt(6)
        pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        pf.first_line_indent = Pt(24)
        pf.widow_control = True

        # Headings
        for name, size, before, after in [
            ("Heading 1", 16, 18, 10),
            ("Heading 2", 13.5, 14, 6),
            ("Heading 3", 12, 10, 4),
        ]:
            st = styles[name]
            _set_font(st, LATIN, EAST_HEAD, size, bold=True, color=OXFORD_BLUE)
            st.paragraph_format.space_before = Pt(before)
            st.paragraph_format.space_after = Pt(after)
            st.paragraph_format.line_spacing = 1.35
            st.paragraph_format.first_line_indent = Pt(0)
            st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
            st.paragraph_format.keep_with_next = True

        # Front matter heading (不进入目录)
        if "Front Heading" not in [s.name for s in styles]:
            fh = styles.add_style("Front Heading", WD_STYLE_TYPE.PARAGRAPH)
            fh.base_style = styles["Normal"]
            _set_font(fh, LATIN, EAST_HEAD, 16, bold=True, color=OXFORD_BLUE)
            fh.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
            fh.paragraph_format.first_line_indent = Pt(0)
            fh.paragraph_format.space_before = Pt(0)
            fh.paragraph_format.space_after = Pt(16)
            fh.paragraph_format.keep_with_next = True

        # Caption
        cap = styles["Caption"]
        _set_font(cap, LATIN, EAST, 10, bold=False, color=DARK)
        cap.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.first_line_indent = Pt(0)
        cap.paragraph_format.space_before = Pt(4)
        cap.paragraph_format.space_after = Pt(4)
        cap.paragraph_format.line_spacing = 1.15

        # Footnote styles
        if "Footnote Text" not in [s.name for s in styles]:
            ft = styles.add_style("Footnote Text", WD_STYLE_TYPE.PARAGRAPH)
            _set_font(ft, LATIN, EAST, 9.5, color=DARK)
            ft.paragraph_format.line_spacing = 1.0
            ft.paragraph_format.space_before = Pt(0)
            ft.paragraph_format.space_after = Pt(2)
            ft.paragraph_format.first_line_indent = Pt(0)
            ft.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        if "Footnote Reference" not in [s.name for s in styles]:
            fr = styles.add_style("Footnote Reference", WD_STYLE_TYPE.CHARACTER)
            fr.font.superscript = True

        # 目录条目样式（供 Word 生成目录后使用）
        for lvl, size, indent in [(1, 12, 0), (2, 11, 0.7), (3, 10.5, 1.4)]:
            name = f"toc {lvl}"
            if name not in [s.name for s in styles]:
                st = styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
                _set_font(st, LATIN, EAST, size, color=DARK)
                st.paragraph_format.left_indent = Cm(indent)
                st.paragraph_format.first_line_indent = Pt(0)
                st.paragraph_format.line_spacing = 1.25
                st.paragraph_format.space_after = Pt(2)
                st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT

    # ------------------------------------------------------------------ 分节 / 页眉页脚
    def new_section(self, page_fmt: str | None = None, start: int = 1,
                    header_text: str | None = None):
        sec = self.doc.add_section(WD_SECTION.NEW_PAGE)
        self._setup_page(sec)
        if page_fmt:
            sectPr = sec._sectPr
            pg = sectPr.find(qn("w:pgNumType"))
            if pg is None:
                pg = OxmlElement("w:pgNumType")
                sectPr.append(pg)
            pg.set(qn("w:fmt"), page_fmt)
            pg.set(qn("w:start"), str(start))
        # 页脚
        footer = sec.footer
        footer.is_linked_to_previous = False
        fp = footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fp.paragraph_format.first_line_indent = Pt(0)
        for r in list(fp.runs):
            r._element.getparent().remove(r._element)
        if page_fmt:
            _add_field(fp, "PAGE", "1", size=10, color="595959")
        # 页眉
        header = sec.header
        header.is_linked_to_previous = False
        hp = header.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        hp.paragraph_format.first_line_indent = Pt(0)
        for r in list(hp.runs):
            r._element.getparent().remove(r._element)
        if header_text:
            hr = hp.add_run(header_text)
            _run_font(hr, size=9, color=GRAY)
            # 页眉下细线
            pPr = hp._p.get_or_add_pPr()
            pbdr = OxmlElement("w:pBdr")
            bottom = OxmlElement("w:bottom")
            bottom.set(qn("w:val"), "single"); bottom.set(qn("w:sz"), "4")
            bottom.set(qn("w:space"), "2"); bottom.set(qn("w:color"), "BFBFBF")
            pbdr.append(bottom)
            pPr.append(pbdr)
        return sec

    def set_first_section_no_number(self):
        """封面节：清空页眉页脚（不显示页码）。"""
        sec = self.doc.sections[0]
        for part in (sec.header, sec.footer):
            part.is_linked_to_previous = False
            for p in part.paragraphs:
                for r in list(p.runs):
                    r._element.getparent().remove(r._element)

    # ------------------------------------------------------------------ 段落与富文本
    def p(self, text="", style="Normal", align=None, indent=None, before=None, after=None,
          size=None, bold=False, color=None, keep_with_next=None, line_spacing=None):
        par = self.doc.add_paragraph(style=style)
        pf = par.paragraph_format
        if align is not None:
            pf.alignment = {"left": WD_ALIGN_PARAGRAPH.LEFT, "center": WD_ALIGN_PARAGRAPH.CENTER,
                            "right": WD_ALIGN_PARAGRAPH.RIGHT, "justify": WD_ALIGN_PARAGRAPH.JUSTIFY}[align]
        if indent is not None:
            pf.first_line_indent = Pt(indent)
        if before is not None:
            pf.space_before = Pt(before)
        if after is not None:
            pf.space_after = Pt(after)
        if keep_with_next is not None:
            pf.keep_with_next = keep_with_next
        if line_spacing is not None:
            pf.line_spacing = line_spacing
        if text:
            self.rich(par, text, size=size, bold=bold, color=color)
        return par

    def rich(self, par, text, size=None, bold=False, color=None):
        """极简富文本：`**加粗**`、`` `等宽` `` 与 `{{fn:key}}` 脚注标记。"""
        tokens = re.split(r"(\*\*.*?\*\*|\{\{fn:[^}]+\}\}|`[^`]+`)", text)
        for tok in tokens:
            if not tok:
                continue
            if tok.startswith("**") and tok.endswith("**"):
                r = par.add_run(tok[2:-2])
                _run_font(r, size=size or 12, bold=True, color=color or DARK)
            elif tok.startswith("{{fn:"):
                key = tok[5:-2]
                self.add_footnote_ref(par, key)
            elif tok.startswith("`") and tok.endswith("`"):
                r = par.add_run(tok[1:-1])
                _run_font(r, latin="Consolas", east=EAST, size=(size or 12) - 1.0, color=color or DARK)
            else:
                r = par.add_run(tok)
                _run_font(r, size=size or 12, bold=bold, color=color or DARK)
        return par

    def body(self, text, **kwargs):
        """正文段落：默认首行缩进 2 字符、两端对齐。"""
        return self.p(text, style="Normal", **kwargs)

    def h1(self, text):
        return self.p(text, style="Heading 1")

    def h2(self, text):
        return self.p(text, style="Heading 2")

    def h3(self, text):
        return self.p(text, style="Heading 3")

    def front_heading(self, text):
        return self.p(text, style="Front Heading")

    def bullets(self, items, size=12, after=3):
        for it in items:
            par = self.doc.add_paragraph(style="Normal")
            pf = par.paragraph_format
            pf.left_indent = Cm(0.75)
            pf.first_line_indent = Cm(-0.45)
            pf.space_after = Pt(after)
            pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            r = par.add_run("• ")
            _run_font(r, size=size)
            self.rich(par, it, size=size)

    def numbered(self, items, size=12, after=3, start=1):
        for idx, it in enumerate(items, start=start):
            par = self.doc.add_paragraph(style="Normal")
            pf = par.paragraph_format
            pf.left_indent = Cm(0.9)
            pf.first_line_indent = Cm(-0.65)
            pf.space_after = Pt(after)
            pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            r = par.add_run(f"（{idx}）")
            _run_font(r, size=size)
            self.rich(par, it, size=size)

    def note(self, text, size=9, after=8, before=0, align="left"):
        return self.p(text, style="Normal", align=align, indent=0, before=before, after=after,
                      size=size, color=GRAY, line_spacing=1.15)

    def page_break(self):
        self.doc.add_page_break()

    # ------------------------------------------------------------------ 脚注
    def add_footnote_ref(self, par, key: str):
        info = self.citations.get(key)
        if info is None:
            raise KeyError(f"未知引用：{key}")
        if key in self._used_cites:
            text = info.get("short") or info["full"]
        else:
            text = info["full"]
            self._used_cites.add(key)
        self._footnotes.append(text)
        fid = len(self._footnotes)
        r = OxmlElement("w:r")
        rpr = OxmlElement("w:rPr")
        rstyle = OxmlElement("w:rStyle"); rstyle.set(qn("w:val"), "FootnoteReference")
        rpr.append(rstyle)
        r.append(rpr)
        ref = OxmlElement("w:footnoteReference"); ref.set(qn("w:id"), str(fid))
        r.append(ref)
        par._p.append(r)

    def _footnotes_xml(self) -> bytes:
        head = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
                f'<w:footnotes {nsdecls("w", "r")}>')
        sep = (
            '<w:footnote w:type="separator" w:id="-1"><w:p><w:pPr><w:spacing w:after="0" w:line="240" w:lineRule="auto"/></w:pPr>'
            '<w:r><w:separator/></w:r></w:p></w:footnote>'
            '<w:footnote w:type="continuationSeparator" w:id="0"><w:p><w:pPr><w:spacing w:after="0" w:line="240" w:lineRule="auto"/></w:pPr>'
            '<w:r><w:continuationSeparator/></w:r></w:p></w:footnote>'
        )
        body = []
        for i, text in enumerate(self._footnotes, start=1):
            body.append(
                f'<w:footnote w:id="{i}"><w:p><w:pPr><w:pStyle w:val="FootnoteText"/></w:pPr>'
                '<w:r><w:rPr><w:rStyle w:val="FootnoteReference"/></w:rPr><w:footnoteRef/></w:r>'
                f'<w:r><w:t xml:space="preserve"> {escape(text)}</w:t></w:r></w:p></w:footnote>'
            )
        return (head + sep + "".join(body) + "</w:footnotes>").encode("utf-8")

    # ------------------------------------------------------------------ 目录与清单
    def front_matter_page(self, heading, kind):
        """kind: toc / tables / figures / abbreviations。"""
        par = self.front_heading(heading)
        par.paragraph_format.page_break_before = True
        if kind == "toc":
            par = self.doc.add_paragraph(style="Normal")
            par.paragraph_format.first_line_indent = Pt(0)
            _add_field(par, 'TOC \\o "1-3" \\h \\z \\u',
                       "（请在 Word 中右键“更新域”生成目录）", size=12)
        elif kind == "tables":
            par = self.doc.add_paragraph(style="Normal")
            par.paragraph_format.first_line_indent = Pt(0)
            _add_field(par, 'TOC \\h \\z \\c "Table"',
                       "（请在 Word 中右键“更新域”生成表格清单）", size=12)
        elif kind == "figures":
            par = self.doc.add_paragraph(style="Normal")
            par.paragraph_format.first_line_indent = Pt(0)
            _add_field(par, 'TOC \\h \\z \\c "Figure"',
                       "（请在 Word 中右键“更新域”生成插图清单）", size=12)

    # ------------------------------------------------------------------ 图表
    def _caption(self, kind, title):
        if kind == "Table":
            self._table_no += 1
            no = self._table_no
        else:
            self._figure_no += 1
            no = self._figure_no
        par = self.doc.add_paragraph(style="Caption")
        r = par.add_run(f"{kind} ")
        _run_font(r, size=10)
        _add_field(par, f"SEQ {kind} \\* ARABIC", str(no), size=10)
        r2 = par.add_run(f". {title}")
        _run_font(r2, size=10)
        return par

    def table_caption(self, title):
        par = self._caption("Table", title)
        par.paragraph_format.keep_with_next = True
        par.paragraph_format.space_before = Pt(10)
        par.paragraph_format.space_after = Pt(4)
        return par

    def figure_caption(self, title):
        par = self._caption("Figure", title)
        par.paragraph_format.space_before = Pt(4)
        par.paragraph_format.space_after = Pt(2)
        return par

    def table(self, headers, rows, col_widths=None, font_size=9.2, header_size=9.2,
              first_col_left=True, caption=None, note=None, align=None, header_bold=True,
              keep_together=None):
        """三线表：顶线/表头下线/底线；表注在下方。"""
        if caption:
            self.table_caption(caption)
        ncol = len(headers)
        table = self.doc.add_table(rows=1, cols=ncol)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False
        tblPr = table._tbl.tblPr
        layout = OxmlElement("w:tblLayout"); layout.set(qn("w:type"), "fixed")
        tblPr.append(layout)
        # 清除表格边框
        borders = OxmlElement("w:tblBorders")
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            el = OxmlElement(f"w:{edge}"); el.set(qn("w:val"), "nil"); borders.append(el)
        tblPr.append(borders)
        # 单元格边距
        margins = OxmlElement("w:tblCellMar")
        for edge, w in (("top", 40), ("bottom", 40), ("left", 70), ("right", 70)):
            el = OxmlElement(f"w:{edge}"); el.set(qn("w:w"), str(w)); el.set(qn("w:type"), "dxa")
            margins.append(el)
        tblPr.append(margins)

        if col_widths is None:
            col_widths = [15.9 / ncol] * ncol
        # 表头
        hdr = table.rows[0]
        trPr = hdr._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:tblHeader"))
        trPr.append(OxmlElement("w:cantSplit"))
        for i, h in enumerate(headers):
            cell = hdr.cells[i]
            cell.width = Cm(col_widths[i])
            _set_cell_text(cell, h, size=header_size, bold=header_bold, align="center")
            _set_cell_borders(cell, top=(12, "002147"), bottom=(6, "002147"),
                              left=None, right=None)
        # 数据行：默认对 ≤9 行的小表保持同页（v1 行为）；v2 补充表显式关闭以避免长 keepNext 链
        if keep_together is None:
            keep_together = len(rows) <= 9
        if keep_together:
            for cell in hdr.cells:
                for par in cell.paragraphs:
                    par.paragraph_format.keep_with_next = True
        for ridx, row in enumerate(rows):
            tr = table.add_row()
            trPr = tr._tr.get_or_add_trPr()
            trPr.append(OxmlElement("w:cantSplit"))
            is_last = ridx == len(rows) - 1
            for i, val in enumerate(row):
                cell = tr.cells[i]
                cell.width = Cm(col_widths[i])
                if align:
                    a = align[i]
                else:
                    a = "left" if (i == 0 and first_col_left) else "center"
                _set_cell_text(cell, val, size=font_size, bold=False, align=a)
                if keep_together and not is_last:
                    for par in cell.paragraphs:
                        par.paragraph_format.keep_with_next = True
                _set_cell_borders(cell, top=None, bottom=(12, "002147") if is_last else None,
                                  left=None, right=None)
        # 表格后留白
        if note:
            self.note(note, size=8.6, after=10, before=3)
        else:
            self.p("", style="Normal", after=8, indent=0)
        return table

    def figure(self, path, caption, width_cm=15.6, note=None):
        par = self.doc.add_paragraph(style="Normal")
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.paragraph_format.first_line_indent = Pt(0)
        par.paragraph_format.space_before = Pt(8)
        par.paragraph_format.space_after = Pt(2)
        par.paragraph_format.keep_with_next = True
        par.add_run().add_picture(str(path), width=Cm(width_cm))
        self.figure_caption(caption)
        if note:
            self.note(note, size=8.6, after=10, align="center")

    # ------------------------------------------------------------------ 保存与脚注 part
    def save(self, path):
        if self._footnotes:
            fn_xml = self._footnotes_xml()
            part = Part(PackURI("/word/footnotes.xml"), CT.WML_FOOTNOTES, fn_xml, self.doc.part.package)
            self.doc.part.relate_to(part, RT.FOOTNOTES)
        self.doc.save(str(path))
        return path


# ---------------------------------------------------------------------------
# Word COM：更新目录/域、保存、导出 PDF（供质检）
# ---------------------------------------------------------------------------
def update_fields_and_export(docx_path, pdf_path=None):
    """用 Word COM 更新目录/域、保存并可选导出 PDF。

    为避免 Word COM 在非 ASCII 路径上偶发挂起，先复制到系统临时目录的
    ASCII 路径，处理完再写回目标位置。
    """
    import os
    import shutil
    import tempfile
    import uuid
    import win32com.client

    docx_path = Path(docx_path)
    pdf_path = Path(pdf_path) if pdf_path else None
    tmpdir = Path(tempfile.gettempdir()) / "claude_word_update"
    tmpdir.mkdir(parents=True, exist_ok=True)
    tmp_docx = tmpdir / f"doc_{uuid.uuid4().hex}.docx"
    shutil.copy2(docx_path, tmp_docx)
    tmp_pdf = tmpdir / f"doc_{uuid.uuid4().hex}.pdf"

    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    doc = None
    try:
        doc = word.Documents.Open(str(tmp_docx), ReadOnly=False, AddToRecentFiles=False)
        for i in range(1, doc.TablesOfContents.Count + 1):
            doc.TablesOfContents(i).Update()
        doc.Fields.Update()
        for i in range(1, doc.TablesOfContents.Count + 1):
            doc.TablesOfContents(i).Update()
        doc.Save()
        if pdf_path:
            doc.ExportAsFixedFormat(str(tmp_pdf), 17)
        info = {
            "pages": int(doc.ComputeStatistics(2)),       # wdStatisticPages
            "tables": int(doc.Tables.Count),
            "footnotes": int(doc.Footnotes.Count),
            "tocs": int(doc.TablesOfContents.Count),
            "words": int(doc.ComputeStatistics(0)),
        }
        doc.Close(False)
        doc = None
        shutil.copy2(tmp_docx, docx_path)
        if pdf_path:
            pdf_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(tmp_pdf, pdf_path)
        return info
    finally:
        if doc is not None:
            try:
                doc.Close(False)
            except Exception:
                pass
        try:
            word.Quit()
        except Exception:
            pass
        for f in (tmp_docx, tmp_pdf):
            try:
                f.unlink()
            except Exception:
                pass


def pdf_to_pngs(pdf_path, out_dir, zoom=1.4, pages=None):
    """用 PyMuPDF 把 PDF 渲染为 PNG 供目检。"""
    import pymupdf

    out_dir.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(str(pdf_path))
    paths = []
    for i, page in enumerate(doc):
        if pages is not None and (i + 1) not in pages:
            continue
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
        p = out_dir / f"page_{i + 1:02d}.png"
        pix.save(str(p))
        paths.append(p)
    doc.close()
    return paths
