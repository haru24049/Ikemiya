"""2026年度情報工学実験2（テーマ1・発表者2）レジュメ .docx をテンプレートから生成する。

特徴:
- テンプレート `2026情報工学実験2 レジュメテンプレート.docx` を直接上書きせず、
  既存スタイル・余白・ヘッダー・1段組タイトル部＋2段組本文部を保持したコピーを生成する。
- 数値は `resume/data/resume_experiment_data.json` から読み込み、グラフは `resume/figures/` の
  高解像度PNG（600 DPI）を埋め込む。
- 図表は本文行内に入れず、2ページ目上部に固定配置（ページ余白上揃えのフローティング枠）する。
- テンプレート点線以下の「執筆上の注意」は完全に削除する。
- 和文句読点は全角「，」「．」、英文・数式内は半角「, 」「. 」を厳守する。
"""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

from lxml import etree
from PIL import Image

RESUME_DIR = Path(__file__).resolve().parent
BASE_DIR = RESUME_DIR.parent
TEMPLATE_DOCX = RESUME_DIR / "template" / "2026情報工学実験2 レジュメテンプレート.docx"
DATA_JSON = RESUME_DIR / "data" / "resume_experiment_data.json"
FIG1_PATH = RESUME_DIR / "figures" / "fig1_roc_auc_by_components.png"
FIG2_PATH = RESUME_DIR / "figures" / "fig2_roc_curves.png"
OUTPUT_DOCX = BASE_DIR / "AJG24049_池宮羽琉_情報工学実験2レジュメ.docx"

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
WP_NS = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
PIC_NS = "http://schemas.openxmlformats.org/drawingml/2006/picture"
REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
CT_NS = "http://schemas.openxmlformats.org/package/2006/content-types"

MM_TO_TWIPS = 1440.0 / 25.4
MM_TO_EMU = 36000.0
# テンプレートの有効本文幅: 11906 - 2 * 1080 = 9746 twips (= 171.91 mm)
USABLE_WIDTH_TWIPS = 9746
# 2段組の1段幅: (9746 - 425) / 2 = 4660 twips (= 82.2 mm)
COL_WIDTH_TWIPS = 4660
BODY_PT = 9.0
BODY_LINE_TWIPS = 232  # 11.6pt exact line pitch (1.29x leading for 9.0pt)


def _w(tag: str) -> str:
    return f"{{{W_NS}}}{tag}"


def _r(tag: str) -> str:
    return f"{{{R_NS}}}{tag}"


def _m(tag: str) -> str:
    return f"{{{M_NS}}}{tag}"


def _wp(tag: str) -> str:
    return f"{{{WP_NS}}}{tag}"


def _a(tag: str) -> str:
    return f"{{{A_NS}}}{tag}"


def _pic(tag: str) -> str:
    return f"{{{PIC_NS}}}{tag}"


def mm_to_twips(mm: float) -> int:
    return int(round(mm * MM_TO_TWIPS))


def mm_to_emu(mm: float) -> int:
    return int(round(mm * MM_TO_EMU))


def make_run(
    text: str,
    size_pt: float | None = None,
    bold: bool = False,
    italic: bool = False,
    vert_align: str | None = None,
    east_asia_hint: bool = True,
) -> etree._Element:
    r = etree.Element(_w("r"))
    rpr = etree.SubElement(r, _w("rPr"))
    if east_asia_hint:
        rfonts = etree.SubElement(rpr, _w("rFonts"))
        rfonts.set(_w("hint"), "eastAsia")
    if bold:
        etree.SubElement(rpr, _w("b"))
        etree.SubElement(rpr, _w("bCs"))
    if italic:
        etree.SubElement(rpr, _w("i"))
        etree.SubElement(rpr, _w("iCs"))
    if size_pt is not None:
        sz_val = str(int(round(size_pt * 2)))
        sz = etree.SubElement(rpr, _w("sz"))
        sz.set(_w("val"), sz_val)
        sz_cs = etree.SubElement(rpr, _w("szCs"))
        sz_cs.set(_w("val"), sz_val)
    if vert_align is not None:
        va = etree.SubElement(rpr, _w("vertAlign"))
        va.set(_w("val"), vert_align)
    t = etree.SubElement(r, _w("t"))
    if text.startswith(" ") or text.endswith(" ") or "  " in text:
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    t.text = text
    return r


def make_paragraph(
    children: list[etree._Element],
    style_id: str | None = None,
    jc: str | None = None,
    space_before_pt: float | None = None,
    space_after_pt: float | None = None,
    line_twips: int | None = None,
    line_rule: str = "exact",
    snap_to_grid: bool = False,
    keep_next: bool = False,
    left_indent_twips: int | None = None,
    hanging_twips: int | None = None,
) -> etree._Element:
    p = etree.Element(_w("p"))
    ppr = etree.SubElement(p, _w("pPr"))
    if style_id is not None:
        ps = etree.SubElement(ppr, _w("pStyle"))
        ps.set(_w("val"), style_id)
    if keep_next:
        etree.SubElement(ppr, _w("keepNext"))
    if not snap_to_grid:
        stg = etree.SubElement(ppr, _w("snapToGrid"))
        stg.set(_w("val"), "0")
    if space_before_pt is not None or space_after_pt is not None or line_twips is not None:
        sp = etree.SubElement(ppr, _w("spacing"))
        if space_before_pt is not None:
            sp.set(_w("before"), str(int(round(space_before_pt * 20))))
        if space_after_pt is not None:
            sp.set(_w("after"), str(int(round(space_after_pt * 20))))
        if line_twips is not None:
            sp.set(_w("line"), str(line_twips))
            sp.set(_w("lineRule"), line_rule)
    if left_indent_twips is not None or hanging_twips is not None:
        ind = etree.SubElement(ppr, _w("ind"))
        if left_indent_twips is not None:
            ind.set(_w("left"), str(left_indent_twips))
        if hanging_twips is not None:
            ind.set(_w("hanging"), str(hanging_twips))
    if jc is not None:
        j = etree.SubElement(ppr, _w("jc"))
        j.set(_w("val"), jc)
    for ch in children:
        p.append(ch)
    return p


def make_body_p(
    runs: list[etree._Element] | str,
    indent: bool = True,
    space_before_pt: float = 0.0,
    space_after_pt: float = 1.2,
    line_twips: int = BODY_LINE_TWIPS,
    size_pt: float = BODY_PT,
) -> etree._Element:
    if isinstance(runs, str):
        prefix = "\u3000" if indent else ""
        run_list = [make_run(prefix + runs, size_pt=size_pt)]
    else:
        run_list = ([make_run("\u3000", size_pt=size_pt)] if indent else []) + runs
    return make_paragraph(
        run_list,
        jc="both",
        space_before_pt=space_before_pt,
        space_after_pt=space_after_pt,
        line_twips=line_twips,
        line_rule="exact",
        snap_to_grid=False,
    )


def make_h1(text: str, space_before_pt: float = 5.5, space_after_pt: float = 2.0) -> etree._Element:
    return make_paragraph(
        [make_run(text, size_pt=10.5, bold=True)],
        style_id="1",
        jc="left",
        space_before_pt=space_before_pt,
        space_after_pt=space_after_pt,
        line_twips=260,
        line_rule="exact",
        snap_to_grid=False,
        keep_next=True,
    )


def make_h2(text: str, space_before_pt: float = 3.8, space_after_pt: float = 1.5) -> etree._Element:
    return make_paragraph(
        [make_run(text, size_pt=9.5, bold=True)],
        style_id="2",
        jc="left",
        space_before_pt=space_before_pt,
        space_after_pt=space_after_pt,
        line_twips=245,
        line_rule="exact",
        snap_to_grid=False,
        keep_next=True,
    )


def _set_border(parent: etree._Element, side: str, val: str, sz: str = "0", color: str = "000000") -> None:
    el = etree.SubElement(parent, _w(side))
    el.set(_w("val"), val)
    if val != "none":
        el.set(_w("sz"), sz)
        el.set(_w("space"), "0")
        el.set(_w("color"), color)


# ---------------------------------------------------------------------------
# OMML 数式ヘルパー（2列無罫テーブルで数式と右端式番号の折り返しを完全防止）
# ---------------------------------------------------------------------------


def _mr(text: str, style: str | None = None, size_pt: float = 9.0) -> etree._Element:
    r = etree.Element(_m("r"))
    if style is not None:
        m_rpr = etree.SubElement(r, _m("rPr"))
        sty = etree.SubElement(m_rpr, _m("sty"))
        sty.set(_m("val"), style)
    w_rpr = etree.SubElement(r, _w("rPr"))
    rf = etree.SubElement(w_rpr, _w("rFonts"))
    rf.set(_w("ascii"), "Cambria Math")
    rf.set(_w("hAnsi"), "Cambria Math")
    sz = etree.SubElement(w_rpr, _w("sz"))
    sz.set(_w("val"), str(int(round(size_pt * 2))))
    t = etree.SubElement(r, _m("t"))
    if text.startswith(" ") or text.endswith(" "):
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    t.text = text
    return r


def _msub(base: etree._Element, sub: etree._Element) -> etree._Element:
    el = etree.Element(_m("sSub"))
    etree.SubElement(el, _m("e")).append(base)
    etree.SubElement(el, _m("sub")).append(sub)
    return el


def _msup(base: etree._Element, sup: etree._Element) -> etree._Element:
    el = etree.Element(_m("sSup"))
    etree.SubElement(el, _m("e")).append(base)
    etree.SubElement(el, _m("sup")).append(sup)
    return el


def _msubsup(base: etree._Element, sub: etree._Element, sup: etree._Element) -> etree._Element:
    el = etree.Element(_m("sSubSup"))
    etree.SubElement(el, _m("e")).append(base)
    etree.SubElement(el, _m("sub")).append(sub)
    etree.SubElement(el, _m("sup")).append(sup)
    return el


def _mnary(
    chr_val: str,
    sub_els: list[etree._Element],
    sup_els: list[etree._Element],
    body_els: list[etree._Element],
) -> etree._Element:
    nary = etree.Element(_m("nary"))
    pr = etree.SubElement(nary, _m("naryPr"))
    etree.SubElement(pr, _m("chr")).set(_m("val"), chr_val)
    etree.SubElement(pr, _m("limLoc")).set(_m("val"), "undOvr")
    sub = etree.SubElement(nary, _m("sub"))
    for x in sub_els:
        sub.append(x)
    sup = etree.SubElement(nary, _m("sup"))
    for x in sup_els:
        sup.append(x)
    e = etree.SubElement(nary, _m("e"))
    for x in body_els:
        e.append(x)
    return nary


def _mdelim(beg: str, end: str, inner: list[etree._Element]) -> etree._Element:
    d = etree.Element(_m("d"))
    dpr = etree.SubElement(d, _m("dPr"))
    etree.SubElement(dpr, _m("begChr")).set(_m("val"), beg)
    etree.SubElement(dpr, _m("endChr")).set(_m("val"), end)
    e = etree.SubElement(d, _m("e"))
    for x in inner:
        e.append(x)
    return d


def make_equation_table(math_children: list[etree._Element], eq_number: str) -> etree._Element:
    """1段幅(4660 twips)内で数式中央揃え＋右端式番号を確実に1行に収める無罫テーブル。"""
    num_w = 460
    eq_w = COL_WIDTH_TWIPS - num_w

    tbl = etree.Element(_w("tbl"))
    tbl_pr = etree.SubElement(tbl, _w("tblPr"))
    tw = etree.SubElement(tbl_pr, _w("tblW"))
    tw.set(_w("w"), str(COL_WIDTH_TWIPS))
    tw.set(_w("type"), "dxa")
    borders = etree.SubElement(tbl_pr, _w("tblBorders"))
    for side in ("top", "bottom", "left", "right", "insideH", "insideV"):
        _set_border(borders, side, "none")
    tl = etree.SubElement(tbl_pr, _w("tblLayout"))
    tl.set(_w("type"), "fixed")
    cm = etree.SubElement(tbl_pr, _w("tblCellMar"))
    for side, val in [("top", "20"), ("bottom", "20"), ("left", "0"), ("right", "0")]:
        m = etree.SubElement(cm, _w(side))
        m.set(_w("w"), val)
        m.set(_w("type"), "dxa")

    grid = etree.SubElement(tbl, _w("tblGrid"))
    for w in (eq_w, num_w):
        gc = etree.SubElement(grid, _w("gridCol"))
        gc.set(_w("w"), str(w))

    tr = etree.SubElement(tbl, _w("tr"))
    etree.SubElement(etree.SubElement(tr, _w("trPr")), _w("cantSplit"))

    # 左セル: 数式
    tc1 = etree.SubElement(tr, _w("tc"))
    tc1_pr = etree.SubElement(tc1, _w("tcPr"))
    tc1_w = etree.SubElement(tc1_pr, _w("tcW"))
    tc1_w.set(_w("w"), str(eq_w))
    tc1_w.set(_w("type"), "dxa")
    etree.SubElement(tc1_pr, _w("vAlign")).set(_w("val"), "center")
    omath = etree.Element(_m("oMath"))
    for ch in math_children:
        omath.append(ch)
    tc1.append(
        make_paragraph(
            [omath],
            jc="center",
            space_before_pt=1.0,
            space_after_pt=1.5,
            line_twips=260,
            line_rule="auto",
        )
    )

    # 右セル: 式番号
    tc2 = etree.SubElement(tr, _w("tc"))
    tc2_pr = etree.SubElement(tc2, _w("tcPr"))
    tc2_w = etree.SubElement(tc2_pr, _w("tcW"))
    tc2_w.set(_w("w"), str(num_w))
    tc2_w.set(_w("type"), "dxa")
    etree.SubElement(tc2_pr, _w("vAlign")).set(_w("val"), "center")
    tc2.append(
        make_paragraph(
            [make_run(eq_number, size_pt=BODY_PT, east_asia_hint=False)],
            jc="right",
            space_before_pt=1.0,
            space_after_pt=1.5,
            line_twips=240,
            line_rule="auto",
        )
    )
    return tbl


def build_eq1_pca() -> etree._Element:
    """(1) y_i = b + sum_{j=1}^{p} f_{ij} a_j"""
    return make_equation_table(
        [
            _msub(_mr("y", "bi", 9.0), _mr("i", None, 9.0)),
            _mr("=", "p", 9.0),
            _mr("b", "bi", 9.0),
            _mr("+", "p", 9.0),
            _mnary(
                "∑",
                [_mr("j", None, 8.0), _mr("=", "p", 8.0), _mr("1", "p", 8.0)],
                [_mr("p", None, 8.0)],
                [_msub(_mr("f", None, 9.0), _mr("ij", None, 9.0)), _msub(_mr("a", "bi", 9.0), _mr("j", None, 9.0))],
            ),
        ],
        "(1)",
    )


def build_eq2_klines() -> etree._Element:
    """(2) L_{KL} = sum_{k=1}^{K} sum_{i=1}^{n} u_{ki} (||x_i - b_k||^2 - |a_k^T (x_i - b_k)|^2)"""
    sz = 8.0
    diff1 = [_msub(_mr("x", "bi", sz), _mr("i", None, sz)), _mr("−", "p", sz), _msub(_mr("b", "bi", sz), _mr("k", None, sz))]
    norm_sq = _msup(_mdelim("‖", "‖", diff1), _mr("2", "p", sz))
    diff2 = [_msub(_mr("x", "bi", sz), _mr("i", None, sz)), _mr("−", "p", sz), _msub(_mr("b", "bi", sz), _mr("k", None, sz))]
    proj_sq = _msup(
        _mdelim("|", "|", [_msubsup(_mr("a", "bi", sz), _mr("k", None, sz), _mr("T", "p", sz)), _mdelim("(", ")", diff2)]),
        _mr("2", "p", sz),
    )
    bracket = _mdelim("(", ")", [norm_sq, _mr("−", "p", sz), proj_sq])
    inner_sum = _mnary(
        "∑",
        [_mr("i", None, 7.5), _mr("=", "p", 7.5), _mr("1", "p", 7.5)],
        [_mr("n", None, 7.5)],
        [_msub(_mr("u", None, sz), _mr("ki", None, sz)), bracket],
    )
    outer_sum = _mnary(
        "∑",
        [_mr("k", None, 7.5), _mr("=", "p", 7.5), _mr("1", "p", 7.5)],
        [_mr("K", None, 7.5)],
        [inner_sum],
    )
    return make_equation_table(
        [
            _msub(_mr("L", None, sz), _mr("KL", "p", sz)),
            _mr("=", "p", sz),
            outer_sum,
        ],
        "(2)",
    )


# ---------------------------------------------------------------------------
# 図表（2ページ目上部固定配置）ヘルパー
# ---------------------------------------------------------------------------


def make_inline_image_p(
    rel_id: str,
    doc_pr_id: int,
    name: str,
    img_path: Path,
    width_mm: float,
) -> etree._Element:
    with Image.open(img_path) as im:
        px_w, px_h = im.size
    height_mm = width_mm * (px_h / px_w)
    cx = mm_to_emu(width_mm)
    cy = mm_to_emu(height_mm)

    r = etree.Element(_w("r"))
    drawing = etree.SubElement(r, _w("drawing"))
    inline = etree.SubElement(drawing, _wp("inline"), distT="0", distB="0", distL="0", distR="0")
    etree.SubElement(inline, _wp("extent"), cx=str(cx), cy=str(cy))
    etree.SubElement(inline, _wp("effectExtent"), l="0", t="0", r="0", b="0")
    etree.SubElement(inline, _wp("docPr"), id=str(doc_pr_id), name=name)
    cnv = etree.SubElement(inline, _wp("cNvGraphicFramePr"))
    etree.SubElement(cnv, _a("graphicFrameLocks"), noChangeAspect="1")

    graphic = etree.SubElement(inline, _a("graphic"))
    gd = etree.SubElement(graphic, _a("graphicData"), uri="http://schemas.openxmlformats.org/drawingml/2006/picture")
    pic = etree.SubElement(gd, _pic("pic"))

    nv = etree.SubElement(pic, _pic("nvPicPr"))
    etree.SubElement(nv, _pic("cNvPr"), id=str(doc_pr_id), name=name)
    etree.SubElement(nv, _pic("cNvPicPr"))

    bf = etree.SubElement(pic, _pic("blipFill"))
    blip = etree.SubElement(bf, _a("blip"))
    blip.set(_r("embed"), rel_id)
    st = etree.SubElement(bf, _a("stretch"))
    etree.SubElement(st, _a("fillRect"))

    sp = etree.SubElement(pic, _pic("spPr"))
    xf = etree.SubElement(sp, _a("xfrm"))
    etree.SubElement(xf, _a("off"), x="0", y="0")
    etree.SubElement(xf, _a("ext"), cx=str(cx), cy=str(cy))
    pg = etree.SubElement(sp, _a("prstGeom"), prst="rect")
    etree.SubElement(pg, _a("avLst"))

    return make_paragraph(
        [r],
        jc="center",
        space_before_pt=0.0,
        space_after_pt=1.5,
        line_twips=240,
        line_rule="auto",
        snap_to_grid=False,
        keep_next=True,
    )


def make_academic_table1(data: dict) -> etree._Element:
    """表1: 各手法の推薦性能比較（全幅 171mm・全行1行収まりの三線表）。"""
    col_widths_mm = [35.0, 35.0, 34.5, 34.5, 32.0]
    total_twips = sum(mm_to_twips(w) for w in col_widths_mm)

    tbl = etree.Element(_w("tbl"))
    tbl_pr = etree.SubElement(tbl, _w("tblPr"))
    tw = etree.SubElement(tbl_pr, _w("tblW"))
    tw.set(_w("w"), str(total_twips))
    tw.set(_w("type"), "dxa")
    etree.SubElement(tbl_pr, _w("jc")).set(_w("val"), "center")

    borders = etree.SubElement(tbl_pr, _w("tblBorders"))
    _set_border(borders, "top", "single", "10", "000000")
    _set_border(borders, "bottom", "single", "10", "000000")
    _set_border(borders, "left", "none")
    _set_border(borders, "right", "none")
    _set_border(borders, "insideH", "single", "4", "D4D4D4")
    _set_border(borders, "insideV", "none")

    etree.SubElement(tbl_pr, _w("tblLayout")).set(_w("type"), "fixed")

    cm = etree.SubElement(tbl_pr, _w("tblCellMar"))
    for side, val in [("top", "22"), ("bottom", "22"), ("left", "40"), ("right", "40")]:
        m = etree.SubElement(cm, _w(side))
        m.set(_w("w"), val)
        m.set(_w("type"), "dxa")

    grid = etree.SubElement(tbl, _w("tblGrid"))
    for w_mm in col_widths_mm:
        etree.SubElement(grid, _w("gridCol")).set(_w("w"), str(mm_to_twips(w_mm)))

    pt = 8.0
    headers = ["手法", "条件", "MAE", "ROC-AUC", "位置づけ"]
    tr_h = etree.SubElement(tbl, _w("tr"))
    trp_h = etree.SubElement(tr_h, _w("trPr"))
    etree.SubElement(trp_h, _w("tblHeader"))
    etree.SubElement(trp_h, _w("cantSplit"))
    for w_mm, h_text in zip(col_widths_mm, headers):
        tc = etree.SubElement(tr_h, _w("tc"))
        tc_pr = etree.SubElement(tc, _w("tcPr"))
        tc_w = etree.SubElement(tc_pr, _w("tcW"))
        tc_w.set(_w("w"), str(mm_to_twips(w_mm)))
        tc_w.set(_w("type"), "dxa")
        _set_border(etree.SubElement(tc_pr, _w("tcBorders")), "bottom", "single", "6", "000000")
        etree.SubElement(tc_pr, _w("vAlign")).set(_w("val"), "center")
        tc.append(
            make_paragraph(
                [make_run(h_text, size_pt=pt, bold=True)],
                jc="center",
                space_before_pt=0,
                space_after_pt=0,
                line_twips=195,
                line_rule="exact",
            )
        )

    compact_notes = {
        "non_personalized_mean": "観光地別全体平均",
        "grouplens_all": "メモリベース基準",
        "kmeans_grouplens_best_auc": "メモリベース最良AUC",
        "kmeans_grouplens_best_mae": "メモリベース最良MAE",
        "pca_best": "通常PCA最良",
        "switching_pca_best_mae": "全手法中でMAE最小",
        "switching_pca_best_auc": "全手法中でAUC最大",
    }

    rows = data["method_comparison"]
    best_mae = min(r["mae"] for r in rows)
    best_auc = max(r["roc_auc"] for r in rows)

    for idx, row in enumerate(rows):
        tr = etree.SubElement(tbl, _w("tr"))
        etree.SubElement(etree.SubElement(tr, _w("trPr")), _w("cantSplit"))
        is_last = idx == len(rows) - 1

        mae_str = f"{row['mae']:.4f}" + (f" (SD {row['mae_sd']:.4f})" if row["mae_sd"] is not None else "")
        auc_str = f"{row['roc_auc']:.4f}" + (f" (SD {row['roc_auc_sd']:.4f})" if row["roc_auc_sd"] is not None else "")
        mae_bold = abs(row["mae"] - best_mae) < 1e-9
        auc_bold = abs(row["roc_auc"] - best_auc) < 1e-9

        cells = [
            (row["label_ja"], "left", False),
            (row["condition"], "center", False),
            (mae_str, "center", mae_bold),
            (auc_str, "center", auc_bold),
            (compact_notes[row["method_id"]], "left", False),
        ]
        for w_mm, (txt, align, is_b) in zip(col_widths_mm, cells):
            tc = etree.SubElement(tr, _w("tc"))
            tc_pr = etree.SubElement(tc, _w("tcPr"))
            tc_w = etree.SubElement(tc_pr, _w("tcW"))
            tc_w.set(_w("w"), str(mm_to_twips(w_mm)))
            tc_w.set(_w("type"), "dxa")
            if is_last:
                _set_border(etree.SubElement(tc_pr, _w("tcBorders")), "bottom", "single", "10", "000000")
            etree.SubElement(tc_pr, _w("vAlign")).set(_w("val"), "center")
            tc.append(
                make_paragraph(
                    [make_run(txt, size_pt=pt, bold=is_b)],
                    jc=align,
                    space_before_pt=0,
                    space_after_pt=0,
                    line_twips=195,
                    line_rule="exact",
                )
            )
    return tbl


def make_page2_top_floating_block(data: dict) -> etree._Element:
    """2ページ目の上端に固定配置する全幅フローティング枠（表1＋図1・図2）。

    w:tblpPr により、余白基準でページ上部中央に固定され、本文編集時に位置がずれない。
    """
    outer = etree.Element(_w("tbl"))
    tbl_pr = etree.SubElement(outer, _w("tblPr"))

    tblp = etree.SubElement(tbl_pr, _w("tblpPr"))
    tblp.set(_w("leftFromText"), "0")
    tblp.set(_w("rightFromText"), "0")
    tblp.set(_w("topFromText"), "0")
    tblp.set(_w("bottomFromText"), "140")
    tblp.set(_w("vertAnchor"), "margin")
    tblp.set(_w("horzAnchor"), "margin")
    tblp.set(_w("tblpXSpec"), "center")
    tblp.set(_w("tblpYSpec"), "top")

    etree.SubElement(tbl_pr, _w("tblOverlap")).set(_w("val"), "never")
    tw = etree.SubElement(tbl_pr, _w("tblW"))
    tw.set(_w("w"), str(USABLE_WIDTH_TWIPS))
    tw.set(_w("type"), "dxa")

    borders = etree.SubElement(tbl_pr, _w("tblBorders"))
    for side in ("top", "bottom", "left", "right", "insideH", "insideV"):
        _set_border(borders, side, "none")

    etree.SubElement(tbl_pr, _w("tblLayout")).set(_w("type"), "fixed")
    cm = etree.SubElement(tbl_pr, _w("tblCellMar"))
    for side in ("top", "bottom", "left", "right"):
        m = etree.SubElement(cm, _w(side))
        m.set(_w("w"), "0")
        m.set(_w("type"), "dxa")

    grid = etree.SubElement(outer, _w("tblGrid"))
    etree.SubElement(grid, _w("gridCol")).set(_w("w"), str(USABLE_WIDTH_TWIPS))

    # Row 1: 表1キャプション + 表1 + 脚注
    tr1 = etree.SubElement(outer, _w("tr"))
    etree.SubElement(etree.SubElement(tr1, _w("trPr")), _w("cantSplit"))
    tc1 = etree.SubElement(tr1, _w("tc"))
    tc1_w = etree.SubElement(etree.SubElement(tc1, _w("tcPr")), _w("tcW"))
    tc1_w.set(_w("w"), str(USABLE_WIDTH_TWIPS))
    tc1_w.set(_w("type"), "dxa")

    tc1.append(
        make_paragraph(
            [make_run("表1　各手法の推薦性能比較（太字は全手法中の最良値）", size_pt=8.8)],
            jc="center",
            space_before_pt=0,
            space_after_pt=2.0,
            line_twips=205,
            line_rule="exact",
            keep_next=True,
        )
    )
    tc1.append(make_academic_table1(data))

    kl = data["klines_summary"]
    kl_str = "，".join(
        f"K={x['K']}: {x['min_objective']:.2f} ({', '.join(map(str, x['cluster_sizes']))})"
        for x in kl
    )
    tc1.append(
        make_paragraph(
            [
                make_run("※ テスト56件（正例32件，負例24件）で評価．k-Linesの最小 L", size_pt=7.5),
                make_run("KL", size_pt=7.5, vert_align="subscript"),
                make_run(f"（括弧内は各群人数）は {kl_str}．", size_pt=7.5),
            ],
            jc="left",
            space_before_pt=2.0,
            space_after_pt=4.5,
            line_twips=185,
            line_rule="exact",
        )
    )

    # Row 2: 図1・図2を左右並列配置する入れ子テーブル
    tr2 = etree.SubElement(outer, _w("tr"))
    etree.SubElement(etree.SubElement(tr2, _w("trPr")), _w("cantSplit"))
    tc2 = etree.SubElement(tr2, _w("tc"))
    tc2_w = etree.SubElement(etree.SubElement(tc2, _w("tcPr")), _w("tcW"))
    tc2_w.set(_w("w"), str(USABLE_WIDTH_TWIPS))
    tc2_w.set(_w("type"), "dxa")

    fig_tbl = etree.Element(_w("tbl"))
    ft_pr = etree.SubElement(fig_tbl, _w("tblPr"))
    ft_w = etree.SubElement(ft_pr, _w("tblW"))
    ft_w.set(_w("w"), str(USABLE_WIDTH_TWIPS))
    ft_w.set(_w("type"), "dxa")
    ft_b = etree.SubElement(ft_pr, _w("tblBorders"))
    for side in ("top", "bottom", "left", "right", "insideH", "insideV"):
        _set_border(ft_b, side, "none")
    etree.SubElement(ft_pr, _w("tblLayout")).set(_w("type"), "fixed")
    ft_cm = etree.SubElement(ft_pr, _w("tblCellMar"))
    for side, val in [("top", "0"), ("bottom", "0"), ("left", "25"), ("right", "25")]:
        m = etree.SubElement(ft_cm, _w(side))
        m.set(_w("w"), val)
        m.set(_w("type"), "dxa")

    half_twips = USABLE_WIDTH_TWIPS // 2
    ft_grid = etree.SubElement(fig_tbl, _w("tblGrid"))
    for _ in range(2):
        etree.SubElement(ft_grid, _w("gridCol")).set(_w("w"), str(half_twips))

    ft_tr = etree.SubElement(fig_tbl, _w("tr"))
    etree.SubElement(etree.SubElement(ft_tr, _w("trPr")), _w("cantSplit"))

    for doc_pr_id, rel_id, name, path, caption in [
        (
            101,
            "rIdResumeFig1",
            "fig1_roc_auc_by_components",
            FIG1_PATH,
            "図1　主成分数 p に対するROC-AUCの推移．",
        ),
        (
            102,
            "rIdResumeFig2",
            "fig2_roc_curves",
            FIG2_PATH,
            "図2　最良モデルのROC曲線比較．",
        ),
    ]:
        ft_tc = etree.SubElement(ft_tr, _w("tc"))
        ft_tcpr = etree.SubElement(ft_tc, _w("tcPr"))
        ft_tcw = etree.SubElement(ft_tcpr, _w("tcW"))
        ft_tcw.set(_w("w"), str(half_twips))
        ft_tcw.set(_w("type"), "dxa")
        etree.SubElement(ft_tcpr, _w("vAlign")).set(_w("val"), "top")

        ft_tc.append(
            make_inline_image_p(
                rel_id=rel_id,
                doc_pr_id=doc_pr_id,
                name=name,
                img_path=path,
                width_mm=73.5,
            )
        )
        ft_tc.append(
            make_paragraph(
                [make_run(caption, size_pt=8.4)],
                jc="center",
                space_before_pt=0.5,
                space_after_pt=1.0,
                line_twips=195,
                line_rule="exact",
            )
        )

    tc2.append(fig_tbl)
    tc2.append(make_paragraph([], space_before_pt=0, space_after_pt=0, line_twips=20, line_rule="exact"))
    return outer


def build_resume_elements(data: dict, title_sect_pr: etree._Element, body_sect_pr: etree._Element) -> list[etree._Element]:
    """レジュメ全要素（1段組タイトル部＋2段組本文部＋2ページ目上部固定図表）を構築する。"""
    els: list[etree._Element] = []

    # ---- Section 1: 1段組タイトル部 ----
    els.append(
        make_paragraph(
            [make_run("スイッチング主成分分析による協調フィルタリングの性能検証", size_pt=15.0, bold=True)],
            style_id="a7",
            jc="center",
            space_before_pt=2.0,
            space_after_pt=4.0,
            line_twips=340,
            line_rule="exact",
        )
    )
    els.append(
        make_paragraph(
            [make_run("AJG24049　池宮 羽琉", size_pt=10.5)],
            style_id="a9",
            jc="right",
            space_before_pt=0.0,
            space_after_pt=6.0,
            line_twips=260,
            line_rule="exact",
        )
    )
    sect_p = etree.Element(_w("p"))
    sect_ppr = etree.SubElement(sect_p, _w("pPr"))
    sp = etree.SubElement(sect_ppr, _w("spacing"))
    sp.set(_w("before"), "0")
    sp.set(_w("after"), "60")
    sp.set(_w("line"), "60")
    sp.set(_w("lineRule"), "exact")
    sect_ppr.append(title_sect_pr)
    els.append(sect_p)

    # ---- Section 2: 2段組本文部 ----
    # 1. はじめに
    els.append(make_h1("１．はじめに", space_before_pt=0.0, space_after_pt=2.0))
    els.append(
        make_body_p(
            "協調フィルタリングは，ユーザ間の嗜好の類似性や評価行列の潜在構造から未評価アイテムの評価値を予測する手法である [1]．"
            "前半で扱われたGroupLensはユーザ間相関に基づくメモリベース手法であり，k-Means法による層別との併用も有効とされる．"
            "一方，主成分分析（PCA） [2] に代表される行列分解型のモデルベース手法は，評価行列を低次元へ縮約して推薦を行う．"
        )
    )
    els.append(
        make_body_p(
            "しかし通常のPCAは全ユーザに共通の主成分軸を仮定するため，多様な嗜好パターンが混在するデータでは表現力に限界がある．"
            "そこで本実験では，ユーザを嗜好クラスターに分割しつつ各群でPCAを適用するk-Lines型スイッチング主成分分析（スイッチングPCA） [3] を検証し，"
            "主成分数 p とクラスター数 K の影響を分析したうえで，非パーソナライズ平均 [1]，通常PCA，GroupLensおよびk-Means+GroupLensと性能を比較する．"
        )
    )

    # 2. スイッチング主成分分析の概説
    els.append(make_h1("２．スイッチング主成分分析の概説"))
    els.append(make_h2("2.1　主成分分析による低階数近似予測"))
    els.append(
        make_body_p(
            [
                make_run("n 人のユーザと m 個のアイテムからなる0-1型評価行列 X において，ユーザ i の評価ベクトルを ", size_pt=BODY_PT),
                make_run("x", size_pt=BODY_PT, bold=True, italic=True),
                make_run("i", size_pt=BODY_PT, vert_align="subscript"),
                make_run(" とする．通常のPCA [2] では，平均ベクトル ", size_pt=BODY_PT),
                make_run("b", size_pt=BODY_PT, bold=True, italic=True),
                make_run(" を引いた中心化データの分散共分散行列から固有値が大きい順に p 本の主成分ベクトル ", size_pt=BODY_PT),
                make_run("a", size_pt=BODY_PT, bold=True, italic=True),
                make_run("1", size_pt=BODY_PT, vert_align="subscript"),
                make_run(", …, ", size_pt=BODY_PT),
                make_run("a", size_pt=BODY_PT, bold=True, italic=True),
                make_run("p", size_pt=BODY_PT, vert_align="subscript"),
                make_run(" を求める．第 j 主成分得点を f", size_pt=BODY_PT),
                make_run("ij", size_pt=BODY_PT, vert_align="subscript"),
                make_run(" = ", size_pt=BODY_PT),
                make_run("a", size_pt=BODY_PT, bold=True, italic=True),
                make_run("j", size_pt=BODY_PT, vert_align="subscript"),
                make_run("T", size_pt=BODY_PT, vert_align="superscript"),
                make_run("(", size_pt=BODY_PT),
                make_run("x", size_pt=BODY_PT, bold=True, italic=True),
                make_run("i", size_pt=BODY_PT, vert_align="subscript"),
                make_run(" − ", size_pt=BODY_PT),
                make_run("b", size_pt=BODY_PT, bold=True, italic=True),
                make_run(") とすると，低階数近似ベクトル ", size_pt=BODY_PT),
                make_run("y", size_pt=BODY_PT, bold=True, italic=True),
                make_run("i", size_pt=BODY_PT, vert_align="subscript"),
                make_run(" は次式で得られる．", size_pt=BODY_PT),
            ]
        )
    )
    els.append(build_eq1_pca())
    els.append(
        make_body_p(
            [
                make_run("復元ベクトル ", size_pt=BODY_PT),
                make_run("y", size_pt=BODY_PT, bold=True, italic=True),
                make_run("i", size_pt=BODY_PT, vert_align="subscript"),
                make_run(" の各要素を連続値の推薦スコアとして用いる．p = 0 の場合は全ユーザに共通の ", size_pt=BODY_PT),
                make_run("b", size_pt=BODY_PT, bold=True, italic=True),
                make_run(" を返すため，観光地別平均による非パーソナライズ平均 [1] と一致する．", size_pt=BODY_PT),
            ]
        )
    )

    els.append(make_h2("2.2　k-Lines法によるスイッチング主成分分析"))
    els.append(
        make_body_p(
            [
                make_run("スイッチングPCAでは，k-Means法の点プロトタイプを1次元直線へ拡張したk-Lines法 [3] によりユーザを K 個のクラスターへ分割し，各群で独立にPCAを適用する．第 k クラスターの直線を平均 ", size_pt=BODY_PT),
                make_run("b", size_pt=BODY_PT, bold=True, italic=True),
                make_run("k", size_pt=BODY_PT, vert_align="subscript"),
                make_run(" と単位方向ベクトル ", size_pt=BODY_PT),
                make_run("a", size_pt=BODY_PT, bold=True, italic=True),
                make_run("k", size_pt=BODY_PT, vert_align="subscript"),
                make_run("（", size_pt=BODY_PT),
                make_run("a", size_pt=BODY_PT, bold=True, italic=True),
                make_run("k", size_pt=BODY_PT, vert_align="subscript"),
                make_run("T", size_pt=BODY_PT, vert_align="superscript"),
                make_run("a", size_pt=BODY_PT, bold=True, italic=True),
                make_run("k", size_pt=BODY_PT, vert_align="subscript"),
                make_run(" = 1）で定義し，帰属度 u", size_pt=BODY_PT),
                make_run("ki", size_pt=BODY_PT, vert_align="subscript"),
                make_run(" ∈ {0, 1}（Σ", size_pt=BODY_PT),
                make_run("k", size_pt=BODY_PT, vert_align="subscript"),
                make_run(" u", size_pt=BODY_PT),
                make_run("ki", size_pt=BODY_PT, vert_align="subscript"),
                make_run(" = 1）の下で次式を最小化する．", size_pt=BODY_PT),
            ]
        )
    )
    els.append(build_eq2_klines())
    els.append(
        make_body_p(
            [
                make_run("本手法は，(1) 各クラスター G", size_pt=BODY_PT),
                make_run("k", size_pt=BODY_PT, vert_align="subscript"),
                make_run(" 内の平均 ", size_pt=BODY_PT),
                make_run("b", size_pt=BODY_PT, bold=True, italic=True),
                make_run("k", size_pt=BODY_PT, vert_align="subscript"),
                make_run(" と第1主成分ベクトル ", size_pt=BODY_PT),
                make_run("a", size_pt=BODY_PT, bold=True, italic=True),
                make_run("k", size_pt=BODY_PT, vert_align="subscript"),
                make_run(" の更新，(2) 各ユーザの最近隣直線への再割当て，を収束まで反復する．"
                         "分割後，各群 G", size_pt=BODY_PT),
                make_run("k", size_pt=BODY_PT, vert_align="subscript"),
                make_run(" に実効次元 p' = min(p, |G", size_pt=BODY_PT),
                make_run("k", size_pt=BODY_PT, vert_align="subscript"),
                make_run("| − 1, m) のPCAを適用し，帰属群のモデルから式(1)と同様に予測スコアを求める．", size_pt=BODY_PT),
            ]
        )
    )

    # 3. 数値実験
    els.append(make_h1("３．数値実験"))
    els.append(make_h2("3.1　実験の概要"))
    els.append(
        make_body_p(
            "1人目の発表と共通の近畿地方観光地評価データ（70人×21観光地）を用いる．"
            "PCAでは欠測値を直接扱えないため，評価値4・5を1（推薦対象），1〜3および欠測値（-9999）を0とする0-1型共起行列へ変換した"
            "（学習行列は1が385件・0が1,085件，テストは56件で正例32件〔57.1%〕・負例24件〔42.9%〕，テスト位置は学習時すべて0でリークなし）．"
        )
    )
    els.append(
        make_body_p(
            [
                make_run("全変量が同一の0-1尺度のためPCAは中心化のみとし，復元スコアはクリッピングせず連続値で評価した"
                         "（完全復元時の微小丸め誤差 10", size_pt=BODY_PT),
                make_run("−12", size_pt=BODY_PT, vert_align="superscript"),
                make_run(" 未満は0.0へ丸め）．"
                         "条件は通常PCA（K = 1）を p ∈ {0, 1, 2, 3, 4, 5, 10, 15, 20}，スイッチングPCAを K ∈ {2, 3, 4, 5}，"
                         "p ∈ {1, 2, 3, 4, 5, 10, 15, 20} とした．"
                         "k-Lines法は乱数シード2026を固定し，各 K で300回のマルチスタート（最大反復100回，|G", size_pt=BODY_PT),
                make_run("k", size_pt=BODY_PT, vert_align="subscript"),
                make_run("| ≥ 2 を保証）を実行して L", size_pt=BODY_PT),
                make_run("KL", size_pt=BODY_PT, vert_align="subscript"),
                make_run(" 最小解を採用した．評価はMAEとROC-AUC [1] で行い，同一テストでのGroupLens系結果と比較した．", size_pt=BODY_PT),
            ]
        )
    )

    # 3.2 実験結果
    els.append(make_h2("3.2　実験結果と考察"))
    els.append(
        make_body_p(
            "主要結果の比較を2ページ目上部の表1に，主成分数 p に対するROC-AUC推移を図1に，最良モデルのROC曲線を図2に示す．"
            "k-Lines法の全1,200試行（300回×4条件）はすべて100回以内に収束し，採用解の反復数は5〜6回であった．"
        )
    )
    els.append(
        make_body_p(
            "表1より，非パーソナライズ平均（MAE 0.5163，ROC-AUC 0.5397）に対し，通常PCAは p = 2 で最良性能（MAE 0.4561，ROC-AUC 0.6927，平均比 +0.1530）を記録した．"
            "ただし通常PCA単体ではGroupLens全員（ROC-AUC 0.7135）およびk-Means+GroupLens最良（K = 2，0.7371，SD 0.0303）に及ばなかった．"
            "これに対しスイッチングPCAは K = 4, p = 5 で全手法中最大のROC-AUC 0.7474（MAE 0.5424）を達成し，"
            "非パーソナライズ平均を +0.2077，通常PCA最良を +0.0547，GroupLens全員を +0.0339，k-Means+GroupLens最良を +0.0103 上回った．"
            "またMAEはスイッチングPCAの K = 2, p = 1 で全手法中最小の0.4544（ROC-AUC 0.6784）となり，K = 2, p = 2 でもROC-AUC 0.7005（MAE 0.4706）と通常PCAを上回った．"
        )
    )

    els.append(
        make_body_p(
            "図1より主成分数 p の影響をみると，両PCA手法とも低次元（p = 1〜5）で嗜好の主要軸を捉えることで高いROC-AUCを示し，"
            "K = 4 では p = 3〜5 で0.7305〜0.7474と安定して高水準を維持した．"
            "一方，p ≥ 10 では学習行列内の未評価0まで再現する過学習が生じ，性能が急落した．"
            "全クラスターで p が中心化後ランク以上に達する条件（K = 3, 4 の p = 20 および K = 5 の p = 15, 20）では完全復元によりテスト予測値が全件0.0（MAE 0.5714，ROC-AUC 0.5000）となり，"
            "ランク直前の K = 1, 2 の p = 20 では最小分散成分のノイズのみが残ってROC-AUCが0.5を下回った（0.4531，0.2982）．"
        )
    )

    # 2ページ目上部に固定配置する図表ブロック（確実に2ページ目に乗る位置にアンカーを配置）
    els.append(make_page2_top_floating_block(data))
    els.append(
        make_body_p(
            [
                make_run("クラスター数 K の影響とメモリベース手法との共通性に着目すると，GroupLens（0.7135 → K = 2 で0.7371）とPCA（0.6927 → K = 4 で0.7474）の双方で事前層別がROC-AUCを改善した．"
                         "逆に過度な分割は両手法で共通してAUCを悪化させた．"
                         "スイッチングPCAでは L", size_pt=BODY_PT),
                make_run("KL", size_pt=BODY_PT, vert_align="subscript"),
                make_run(" が K の増加に伴い単調減少（183.63 → 135.80）する一方，K = 5 では最小群が9人・10人へ細分化され推定が不安定化し，最良AUCは0.6322（p = 3）へ低下した．"
                         "k-Means+GroupLensでも K = 8 でMAEは最小（0.4619）だがROC-AUCは0.6884（SD 0.0498）へ低下しており，学習誤差 L", size_pt=BODY_PT),
                make_run("KL", size_pt=BODY_PT, vert_align="subscript"),
                make_run(" のみでは適切な K を選べないことが確認された．", size_pt=BODY_PT),
            ]
        )
    )
    els.append(
        make_body_p(
            "図2のROC曲線では，スイッチングPCA（K = 4, p = 5）が偽陽性率の中〜高領域を中心に通常PCA（p = 2）を上回る真陽性率を示している．"
            "またテスト56件の正例率は57.1%のため全件1予測でもMAEは0.4286（24/56）となるが，0-1型行列では欠測値も0として学習され予測値が低めに偏るため全手法が0.4286を上回り，"
            "MAE最良条件とAUC最良条件も一致しなかった．よって0-1型推薦では閾値非依存のROC-AUCを主指標とすべきである．"
            "なお，テスト56件という規模からk-Means+GroupLens最良（0.7371 ± 0.0303）との差（+0.0103）は標準偏差の範囲内である点，"
            "テストAUC最大による条件選定の楽観性，およびk-Lines法の局所解依存性（K ≥ 3 では300試行すべてが異なる解に収束）には留意を要する．"
        )
    )

    # 4. おわりに
    els.append(make_h1("４．おわりに"))
    els.append(
        make_body_p(
            "本実験では，0-1型観光地評価データに対し通常PCAとk-Lines型スイッチングPCAを適用し，GroupLens系手法と比較した．"
            "スイッチングPCA（K = 4, p = 5）は全手法中最大のROC-AUC 0.7474を達成し，"
            "通常PCA単体（0.6927）では及ばなかったGroupLens（0.7135）およびk-Means+GroupLens（0.7371）を上回る推薦順位づけ性能を示した．"
            "またメモリベース・PCAベース双方で，適度なユーザ層別が有効である一方，過度な分割や高次元復元（p ≥ 10）が汎化性能を損なうことが明らかとなった．"
            "今後は，学習データ内の交差検証による (K, p) の客観的選定，k-Lines法の初期値依存性の軽減，および大規模データでの有意性検証が課題である．"
        )
    )

    # 参考文献
    els.append(make_h1("参考文献", space_before_pt=5.0, space_after_pt=2.0))
    refs = [
        '[1] J. L. Herlocker, J. A. Konstan, A. Borchers, and J. Riedl: "An Algorithmic Framework for Performing Collaborative Filtering", Proc. of ACM SIGIR \'99, pp. 230-237, 1999.',
        "[2] I. T. Jolliffe: Principal Component Analysis, Second Edition, Springer, 2002.",
        '[3] J. C. Bezdek, C. Coray, R. Gunderson, and J. Watson: "Detection and Characterization of Cluster Substructure I. Linear Structure: Fuzzy c-Lines", SIAM Journal on Applied Mathematics, Vol. 40, No. 2, pp. 339-357, 1981.',
    ]
    for ref in refs:
        els.append(
            make_paragraph(
                [make_run(ref, size_pt=8.0, east_asia_hint=False)],
                jc="left",
                space_before_pt=0.0,
                space_after_pt=1.5,
                line_twips=200,
                line_rule="exact",
                left_indent_twips=300,
                hanging_twips=300,
            )
        )

    els.append(body_sect_pr)
    return els


def check_punctuation(doc_xml: etree._Element) -> list[str]:
    """和文・英文の句読点ルール違反を自動検査する。"""
    ns = {"w": W_NS}
    issues: list[str] = []
    for idx, p in enumerate(doc_xml.xpath(".//w:p", namespaces=ns)):
        txt = "".join(p.xpath(".//w:t/text()", namespaces=ns))
        if not txt.strip():
            continue
        if "、" in txt:
            issues.append(f"P{idx}: 禁止文字「、」を検出: {txt}")
        if "。" in txt:
            issues.append(f"P{idx}: 禁止文字「。」を検出: {txt}")
        if re.search(r"[\u3040-\u30ff\u4e00-\u9fff][,.]", txt):
            issues.append(f"P{idx}: 和文直後の半角「,」「.」を検出: {txt}")
    return issues


def main() -> None:
    if not TEMPLATE_DOCX.exists():
        raise FileNotFoundError(f"Template not found: {TEMPLATE_DOCX}")
    for path in (DATA_JSON, FIG1_PATH, FIG2_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required input not found: {path}")

    data = json.loads(DATA_JSON.read_text(encoding="utf-8"))

    with zipfile.ZipFile(TEMPLATE_DOCX, "r") as zin:
        orig_doc = etree.fromstring(zin.read("word/document.xml"))
        orig_rels = etree.fromstring(zin.read("word/_rels/document.xml.rels"))
        orig_ct = etree.fromstring(zin.read("[Content_Types].xml"))

        ns = {"w": W_NS}
        body = orig_doc.find("w:body", ns)

        title_sect_pr = body.xpath("./w:p/w:pPr/w:sectPr", namespaces=ns)[0]
        body_sect_pr = body.find("w:sectPr", ns)

        for child in list(body):
            body.remove(child)
        for el in build_resume_elements(data, title_sect_pr, body_sect_pr):
            body.append(el)

        punct_issues = check_punctuation(orig_doc)
        if punct_issues:
            print("WARNING: Punctuation issues found:")
            for issue in punct_issues:
                print(" ", issue)
        else:
            print("Punctuation check PASSED (0 violations).")

        for rid, target in [
            ("rIdResumeFig1", "media/resume_fig1.png"),
            ("rIdResumeFig2", "media/resume_fig2.png"),
        ]:
            rel = etree.SubElement(orig_rels, f"{{{REL_NS}}}Relationship")
            rel.set("Id", rid)
            rel.set("Type", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image")
            rel.set("Target", target)

        has_png = any(
            el.get("Extension", "").lower() == "png"
            for el in orig_ct.findall(f"{{{CT_NS}}}Default")
        )
        if not has_png:
            png_ct = etree.SubElement(orig_ct, f"{{{CT_NS}}}Default")
            png_ct.set("Extension", "png")
            png_ct.set("ContentType", "image/png")

        new_doc_bytes = etree.tostring(orig_doc, xml_declaration=True, encoding="UTF-8", standalone=True)
        new_rels_bytes = etree.tostring(orig_rels, xml_declaration=True, encoding="UTF-8", standalone=True)
        new_ct_bytes = etree.tostring(orig_ct, xml_declaration=True, encoding="UTF-8", standalone=True)

        with zipfile.ZipFile(OUTPUT_DOCX, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                if item.filename == "word/document.xml":
                    zout.writestr(item, new_doc_bytes)
                elif item.filename == "word/_rels/document.xml.rels":
                    zout.writestr(item, new_rels_bytes)
                elif item.filename == "[Content_Types].xml":
                    zout.writestr(item, new_ct_bytes)
                else:
                    zout.writestr(item, zin.read(item.filename))
            zout.write(FIG1_PATH, "word/media/resume_fig1.png")
            zout.write(FIG2_PATH, "word/media/resume_fig2.png")

    print(f"Generated resume docx: {OUTPUT_DOCX} ({OUTPUT_DOCX.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
