"""案Aに基づく結果報告Word資料（A4・2ページ、10.5pt・添付課題レポート書式準拠）を生成する。

グラフは新規生成せず、既存の results/graphs/ 内の元グラフを使用する。
"""

from __future__ import annotations

from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from lxml import etree
from PIL import Image

from data_loader import load_theme_data

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
GRAPH_DIR = RESULTS_DIR / "graphs"
OUTPUT_DOCX = BASE_DIR / "テーマ2_主成分分析による推薦性能の検証_結果報告.docx"

ORIGINAL_GRAPHS = {
    "mae": GRAPH_DIR / "mae_comparison.png",
    "roc_auc": GRAPH_DIR / "roc_auc_comparison.png",
    "roc": GRAPH_DIR / "roc_curves.png",
}

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
WP_NS = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
PIC_NS = "http://schemas.openxmlformats.org/drawingml/2006/picture"
REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
CT_NS = "http://schemas.openxmlformats.org/package/2006/content-types"

NSMAP = {"w": W_NS, "r": R_NS, "wp": WP_NS, "a": A_NS, "pic": PIC_NS}

MM_TO_TWIPS = 1440.0 / 25.4
MM_TO_EMU = 36000.0
MARGIN_LR_MM = 20.0
MARGIN_TB_MM = 18.0
USABLE_WIDTH_MM = 210.0 - 2.0 * MARGIN_LR_MM  # 170.0 mm
DOCX_FONT = "メイリオ"
BODY_PT = 10.5


def load_experiment_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """結果CSVとテストデータを読み込む。"""
    pca_df = pd.read_csv(RESULTS_DIR / "pca_results.csv")
    sw_df = pd.read_csv(RESULTS_DIR / "switching_pca_results.csv")
    runs_df = pd.read_csv(RESULTS_DIR / "k_lines_runs.csv")
    theme_data = load_theme_data(BASE_DIR)
    return pca_df, sw_df, runs_df, theme_data.train_matrix, theme_data.test_labels


# ---------------------------------------------------------------------------
# OOXML (.docx) ヘルパー
# ---------------------------------------------------------------------------


def _w(tag: str) -> str:
    return f"{{{W_NS}}}{tag}"


def _r(tag: str) -> str:
    return f"{{{R_NS}}}{tag}"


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


def make_rpr(
    size_pt: float = BODY_PT,
    bold: bool = False,
    vert_align: str | None = None,
    font_name: str = DOCX_FONT,
) -> etree._Element:
    rpr = etree.Element(_w("rPr"))
    rfonts = etree.SubElement(rpr, _w("rFonts"))
    rfonts.set(_w("ascii"), font_name)
    rfonts.set(_w("hAnsi"), font_name)
    rfonts.set(_w("eastAsia"), font_name)
    rfonts.set(_w("cs"), font_name)
    if bold:
        etree.SubElement(rpr, _w("b"))
        etree.SubElement(rpr, _w("bCs"))
    sz_val = str(int(round(size_pt * 2)))
    sz = etree.SubElement(rpr, _w("sz"))
    sz.set(_w("val"), sz_val)
    sz_cs = etree.SubElement(rpr, _w("szCs"))
    sz_cs.set(_w("val"), sz_val)
    if vert_align is not None:
        va = etree.SubElement(rpr, _w("vertAlign"))
        va.set(_w("val"), vert_align)
    return rpr


def make_run(
    text: str,
    size_pt: float = BODY_PT,
    bold: bool = False,
    vert_align: str | None = None,
) -> etree._Element:
    r = etree.Element(_w("r"))
    r.append(make_rpr(size_pt=size_pt, bold=bold, vert_align=vert_align))
    t = etree.SubElement(r, _w("t"))
    if text.startswith(" ") or text.endswith(" ") or "  " in text:
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    t.text = text
    return r


def make_paragraph(
    runs: list[etree._Element],
    jc: str | None = None,
    space_before_pt: float = 0.0,
    space_after_pt: float = 0.0,
    line_twips: int = 270,
    first_line_twips: int = 0,
    keep_next: bool = False,
) -> etree._Element:
    p = etree.Element(_w("p"))
    ppr = etree.SubElement(p, _w("pPr"))
    if jc is not None:
        el = etree.SubElement(ppr, _w("jc"))
        el.set(_w("val"), jc)
    spacing = etree.SubElement(ppr, _w("spacing"))
    spacing.set(_w("before"), str(int(round(space_before_pt * 20))))
    spacing.set(_w("after"), str(int(round(space_after_pt * 20))))
    spacing.set(_w("line"), str(line_twips))
    spacing.set(_w("lineRule"), "auto")
    if first_line_twips:
        ind = etree.SubElement(ppr, _w("ind"))
        ind.set(_w("firstLine"), str(first_line_twips))
    if keep_next:
        etree.SubElement(ppr, _w("keepNext"))
    etree.SubElement(ppr, _w("autoSpaceDE"))
    etree.SubElement(ppr, _w("autoSpaceDN"))
    for run in runs:
        p.append(run)
    return p


def make_text_p(
    text: str,
    size_pt: float = BODY_PT,
    bold: bool = False,
    jc: str | None = None,
    space_before_pt: float = 0.0,
    space_after_pt: float = 0.0,
    line_twips: int = 270,
    first_line_twips: int = 0,
    keep_next: bool = False,
) -> etree._Element:
    return make_paragraph(
        [make_run(text, size_pt=size_pt, bold=bold)],
        jc=jc,
        space_before_pt=space_before_pt,
        space_after_pt=space_after_pt,
        line_twips=line_twips,
        first_line_twips=first_line_twips,
        keep_next=keep_next,
    )


def make_page_break() -> etree._Element:
    p = etree.Element(_w("p"))
    ppr = etree.SubElement(p, _w("pPr"))
    spacing = etree.SubElement(ppr, _w("spacing"))
    spacing.set(_w("before"), "0")
    spacing.set(_w("after"), "0")
    spacing.set(_w("line"), "240")
    spacing.set(_w("lineRule"), "auto")
    r = etree.SubElement(p, _w("r"))
    br = etree.SubElement(r, _w("br"))
    br.set(_w("type"), "page")
    return p


def make_inline_image_paragraph(
    rel_id: str,
    doc_pr_id: int,
    name: str,
    img_path: Path,
    width_mm: float,
    space_before_pt: float = 0.0,
    space_after_pt: float = 0.0,
    keep_next: bool = False,
) -> etree._Element:
    with Image.open(img_path) as im:
        px_w, px_h = im.size
    height_mm = width_mm * (px_h / px_w)
    cx = mm_to_emu(width_mm)
    cy = mm_to_emu(height_mm)

    r = etree.Element(_w("r"))
    drawing = etree.SubElement(r, _w("drawing"))
    inline = etree.SubElement(
        drawing,
        _wp("inline"),
        distT="0",
        distB="0",
        distL="0",
        distR="0",
    )
    etree.SubElement(inline, _wp("extent"), cx=str(cx), cy=str(cy))
    etree.SubElement(inline, _wp("effectExtent"), l="0", t="0", r="0", b="0")
    etree.SubElement(inline, _wp("docPr"), id=str(doc_pr_id), name=name)
    c_nv_gfx = etree.SubElement(inline, _wp("cNvGraphicFramePr"))
    etree.SubElement(c_nv_gfx, _a("graphicFrameLocks"), noChangeAspect="1")

    graphic = etree.SubElement(inline, _a("graphic"))
    graphic_data = etree.SubElement(
        graphic,
        _a("graphicData"),
        uri="http://schemas.openxmlformats.org/drawingml/2006/picture",
    )
    pic = etree.SubElement(graphic_data, _pic("pic"))

    nv_pic_pr = etree.SubElement(pic, _pic("nvPicPr"))
    etree.SubElement(nv_pic_pr, _pic("cNvPr"), id=str(doc_pr_id), name=name)
    etree.SubElement(nv_pic_pr, _pic("cNvPicPr"))

    blip_fill = etree.SubElement(pic, _pic("blipFill"))
    blip = etree.SubElement(blip_fill, _a("blip"))
    blip.set(_r("embed"), rel_id)
    stretch = etree.SubElement(blip_fill, _a("stretch"))
    etree.SubElement(stretch, _a("fillRect"))

    sp_pr = etree.SubElement(pic, _pic("spPr"))
    xfrm = etree.SubElement(sp_pr, _a("xfrm"))
    etree.SubElement(xfrm, _a("off"), x="0", y="0")
    etree.SubElement(xfrm, _a("ext"), cx=str(cx), cy=str(cy))
    prst_geom = etree.SubElement(sp_pr, _a("prstGeom"), prst="rect")
    etree.SubElement(prst_geom, _a("avLst"))

    return make_paragraph(
        [r],
        jc="center",
        space_before_pt=space_before_pt,
        space_after_pt=space_after_pt,
        line_twips=240,
        keep_next=keep_next,
    )


def _set_border(
    parent: etree._Element,
    side: str,
    val: str,
    sz: str = "0",
    color: str = "000000",
) -> None:
    el = etree.SubElement(parent, _w(side))
    el.set(_w("val"), val)
    if val != "none":
        el.set(_w("sz"), sz)
        el.set(_w("space"), "0")
        el.set(_w("color"), color)


def make_report_table(
    col_widths_mm: list[float],
    header_cells: list[list[etree._Element]],
    body_rows: list[list[tuple[list[etree._Element], str]]],
) -> etree._Element:
    """添付課題レポート書式（上下黒太線・ヘッダ下黒線・行間薄灰細線・縦線なし）の表を作る。"""
    total_twips = sum(mm_to_twips(w) for w in col_widths_mm)
    tbl = etree.Element(_w("tbl"))

    tbl_pr = etree.SubElement(tbl, _w("tblPr"))
    tbl_w = etree.SubElement(tbl_pr, _w("tblW"))
    tbl_w.set(_w("w"), str(total_twips))
    tbl_w.set(_w("type"), "dxa")
    jc = etree.SubElement(tbl_pr, _w("jc"))
    jc.set(_w("val"), "center")

    tbl_borders = etree.SubElement(tbl_pr, _w("tblBorders"))
    _set_border(tbl_borders, "top", "single", "12", "000000")
    _set_border(tbl_borders, "bottom", "single", "12", "000000")
    _set_border(tbl_borders, "left", "none")
    _set_border(tbl_borders, "right", "none")
    _set_border(tbl_borders, "insideH", "single", "4", "D0D0D0")
    _set_border(tbl_borders, "insideV", "none")

    tbl_layout = etree.SubElement(tbl_pr, _w("tblLayout"))
    tbl_layout.set(_w("type"), "fixed")

    tbl_cell_mar = etree.SubElement(tbl_pr, _w("tblCellMar"))
    for side, val in [("top", "50"), ("bottom", "50"), ("left", "70"), ("right", "70")]:
        m = etree.SubElement(tbl_cell_mar, _w(side))
        m.set(_w("w"), val)
        m.set(_w("type"), "dxa")

    tbl_grid = etree.SubElement(tbl, _w("tblGrid"))
    for w_mm in col_widths_mm:
        gc = etree.SubElement(tbl_grid, _w("gridCol"))
        gc.set(_w("w"), str(mm_to_twips(w_mm)))

    # Header row（添付書式に合わせてヘッダは太字なし・中央揃え）
    hdr_tr = etree.SubElement(tbl, _w("tr"))
    hdr_trpr = etree.SubElement(hdr_tr, _w("trPr"))
    etree.SubElement(hdr_trpr, _w("tblHeader"))
    etree.SubElement(hdr_trpr, _w("cantSplit"))
    for w_mm, runs in zip(col_widths_mm, header_cells):
        tc = etree.SubElement(hdr_tr, _w("tc"))
        tc_pr = etree.SubElement(tc, _w("tcPr"))
        tc_w = etree.SubElement(tc_pr, _w("tcW"))
        tc_w.set(_w("w"), str(mm_to_twips(w_mm)))
        tc_w.set(_w("type"), "dxa")
        tc_borders = etree.SubElement(tc_pr, _w("tcBorders"))
        _set_border(tc_borders, "bottom", "single", "6", "000000")
        va = etree.SubElement(tc_pr, _w("vAlign"))
        va.set(_w("val"), "center")
        tc.append(make_paragraph(runs, jc="center", line_twips=240))

    # Body rows
    for row_idx, row in enumerate(body_rows):
        tr = etree.SubElement(tbl, _w("tr"))
        trpr = etree.SubElement(tr, _w("trPr"))
        etree.SubElement(trpr, _w("cantSplit"))
        is_last = row_idx == len(body_rows) - 1
        for w_mm, (runs, align) in zip(col_widths_mm, row):
            tc = etree.SubElement(tr, _w("tc"))
            tc_pr = etree.SubElement(tc, _w("tcPr"))
            tc_w = etree.SubElement(tc_pr, _w("tcW"))
            tc_w.set(_w("w"), str(mm_to_twips(w_mm)))
            tc_w.set(_w("type"), "dxa")
            if is_last:
                tc_borders = etree.SubElement(tc_pr, _w("tcBorders"))
                _set_border(tc_borders, "bottom", "single", "12", "000000")
            va = etree.SubElement(tc_pr, _w("vAlign"))
            va.set(_w("val"), "center")
            tc.append(make_paragraph(runs, jc=align, line_twips=240))

    return tbl


def make_figure_pair_table(
    left_img_rel: str,
    left_img_path: Path,
    left_caption: str,
    right_img_rel: str,
    right_img_path: Path,
    right_caption: str,
    img_width_mm: float = 79.0,
) -> etree._Element:
    """罫線なし2列テーブルで図1・図2を左右に並べる。"""
    cell_width_mm = USABLE_WIDTH_MM / 2.0
    tbl = etree.Element(_w("tbl"))

    tbl_pr = etree.SubElement(tbl, _w("tblPr"))
    tbl_w = etree.SubElement(tbl_pr, _w("tblW"))
    tbl_w.set(_w("w"), str(mm_to_twips(USABLE_WIDTH_MM)))
    tbl_w.set(_w("type"), "dxa")
    jc = etree.SubElement(tbl_pr, _w("jc"))
    jc.set(_w("val"), "center")

    tbl_borders = etree.SubElement(tbl_pr, _w("tblBorders"))
    for side in ("top", "bottom", "left", "right", "insideH", "insideV"):
        _set_border(tbl_borders, side, "none")

    tbl_layout = etree.SubElement(tbl_pr, _w("tblLayout"))
    tbl_layout.set(_w("type"), "fixed")

    tbl_cell_mar = etree.SubElement(tbl_pr, _w("tblCellMar"))
    for side, val in [("top", "15"), ("bottom", "15"), ("left", "20"), ("right", "20")]:
        m = etree.SubElement(tbl_cell_mar, _w(side))
        m.set(_w("w"), val)
        m.set(_w("type"), "dxa")

    tbl_grid = etree.SubElement(tbl, _w("tblGrid"))
    for _ in range(2):
        gc = etree.SubElement(tbl_grid, _w("gridCol"))
        gc.set(_w("w"), str(mm_to_twips(cell_width_mm)))

    tr = etree.SubElement(tbl, _w("tr"))
    trpr = etree.SubElement(tr, _w("trPr"))
    etree.SubElement(trpr, _w("cantSplit"))

    for doc_pr_id, name, rel_id, img_path, caption in [
        (1, "fig1_mae_comparison", left_img_rel, left_img_path, left_caption),
        (2, "fig2_roc_auc_comparison", right_img_rel, right_img_path, right_caption),
    ]:
        tc = etree.SubElement(tr, _w("tc"))
        tc_pr = etree.SubElement(tc, _w("tcPr"))
        tc_w = etree.SubElement(tc_pr, _w("tcW"))
        tc_w.set(_w("w"), str(mm_to_twips(cell_width_mm)))
        tc_w.set(_w("type"), "dxa")
        va = etree.SubElement(tc_pr, _w("vAlign"))
        va.set(_w("val"), "top")
        tc.append(
            make_inline_image_paragraph(
                rel_id=rel_id,
                doc_pr_id=doc_pr_id,
                name=name,
                img_path=img_path,
                width_mm=img_width_mm,
                space_before_pt=2,
                space_after_pt=3,
                keep_next=True,
            )
        )
        tc.append(
            make_text_p(
                caption,
                size_pt=9.5,
                bold=False,
                jc="center",
                space_before_pt=0,
                space_after_pt=0,
                line_twips=252,
            )
        )

    return tbl


def build_styles_xml() -> bytes:
    styles = etree.Element(_w("styles"), nsmap={"w": W_NS})
    doc_defaults = etree.SubElement(styles, _w("docDefaults"))
    rpr_default = etree.SubElement(doc_defaults, _w("rPrDefault"))
    rpr_default.append(make_rpr(size_pt=BODY_PT))
    ppr_default = etree.SubElement(doc_defaults, _w("pPrDefault"))
    ppr = etree.SubElement(ppr_default, _w("pPr"))
    spacing = etree.SubElement(ppr, _w("spacing"))
    spacing.set(_w("after"), "0")
    spacing.set(_w("line"), "270")
    spacing.set(_w("lineRule"), "auto")

    normal = etree.SubElement(styles, _w("style"))
    normal.set(_w("type"), "paragraph")
    normal.set(_w("default"), "1")
    normal.set(_w("styleId"), "Normal")
    name = etree.SubElement(normal, _w("name"))
    name.set(_w("val"), "Normal")
    etree.SubElement(normal, _w("qFormat"))
    return etree.tostring(styles, xml_declaration=True, encoding="UTF-8", standalone=True)


def build_content_types_xml() -> bytes:
    types = etree.Element(f"{{{CT_NS}}}Types", nsmap={None: CT_NS})
    for ext, ctype in [
        ("rels", "application/vnd.openxmlformats-package.relationships+xml"),
        ("xml", "application/xml"),
        ("png", "image/png"),
    ]:
        el = etree.SubElement(types, f"{{{CT_NS}}}Default")
        el.set("Extension", ext)
        el.set("ContentType", ctype)
    for part, ctype in [
        (
            "/word/document.xml",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml",
        ),
        (
            "/word/styles.xml",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml",
        ),
    ]:
        el = etree.SubElement(types, f"{{{CT_NS}}}Override")
        el.set("PartName", part)
        el.set("ContentType", ctype)
    return etree.tostring(types, xml_declaration=True, encoding="UTF-8", standalone=True)


def build_root_rels_xml() -> bytes:
    rels = etree.Element(f"{{{REL_NS}}}Relationships", nsmap={None: REL_NS})
    rel = etree.SubElement(rels, f"{{{REL_NS}}}Relationship")
    rel.set("Id", "rId1")
    rel.set(
        "Type",
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument",
    )
    rel.set("Target", "word/document.xml")
    return etree.tostring(rels, xml_declaration=True, encoding="UTF-8", standalone=True)


def build_document_rels_xml() -> bytes:
    rels = etree.Element(f"{{{REL_NS}}}Relationships", nsmap={None: REL_NS})
    entries = [
        (
            "rIdStyles",
            "http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles",
            "styles.xml",
        ),
        (
            "rIdImg1",
            "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image",
            "media/image1.png",
        ),
        (
            "rIdImg2",
            "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image",
            "media/image2.png",
        ),
        (
            "rIdImg3",
            "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image",
            "media/image3.png",
        ),
    ]
    for rid, rtype, target in entries:
        el = etree.SubElement(rels, f"{{{REL_NS}}}Relationship")
        el.set("Id", rid)
        el.set("Type", rtype)
        el.set("Target", target)
    return etree.tostring(rels, xml_declaration=True, encoding="UTF-8", standalone=True)


def build_document_xml(
    pca_df: pd.DataFrame,
    sw_df: pd.DataFrame,
    runs_df: pd.DataFrame,
    train_matrix: np.ndarray,
    test_labels: np.ndarray,
    graph_paths: dict[str, Path],
) -> bytes:
    # 動的集計値の算出
    n_train_pos = int((train_matrix == 1).sum())
    n_train_neg = int((train_matrix == 0).sum())
    n_test = int(len(test_labels))
    n_test_pos = int((test_labels == 1).sum())
    n_test_neg = int((test_labels == 0).sum())
    pos_rate_pct = 100.0 * n_test_pos / n_test
    const_mae = n_test_neg / n_test

    n_runs = int(len(runs_df))
    n_converged = int(runs_df["converged"].sum())
    selected_iters = sw_df["iterations"].astype(int)
    iter_min, iter_max = int(selected_iters.min()), int(selected_iters.max())

    base_row = pca_df.loc[pca_df["components"] == 0].iloc[0]
    pca_nz = pca_df.loc[pca_df["components"] >= 1]
    pca_best_mae_row = pca_nz.loc[pca_nz["mae"].idxmin()]
    pca_best_auc_row = pca_nz.loc[pca_nz["roc_auc"].idxmax()]

    global_best_mae_row = sw_df.loc[sw_df["mae"].idxmin()]
    global_best_auc_row = sw_df.loc[sw_df["roc_auc"].idxmax()]

    k4_p35 = sw_df.loc[(sw_df["clusters"] == 4) & (sw_df["components"].isin([3, 4, 5]))]
    k4_p35_min, k4_p35_max = float(k4_p35["roc_auc"].min()), float(k4_p35["roc_auc"].max())

    k2_obj = float(sw_df.loc[sw_df["clusters"] == 2, "objective"].iloc[0])
    k5_obj = float(sw_df.loc[sw_df["clusters"] == 5, "objective"].iloc[0])
    k5_auc_best = float(sw_df.loc[sw_df["clusters"] == 5, "roc_auc"].max())

    k1_p20_auc = float(pca_df.loc[pca_df["components"] == 20, "roc_auc"].iloc[0])
    k2_p20_auc = float(
        sw_df.loc[(sw_df["clusters"] == 2) & (sw_df["components"] == 20), "roc_auc"].iloc[0]
    )
    k4_p20_mae = float(
        sw_df.loc[(sw_df["clusters"] == 4) & (sw_df["components"] == 20), "mae"].iloc[0]
    )
    k4_p20_auc = float(
        sw_df.loc[(sw_df["clusters"] == 4) & (sw_df["components"] == 20), "roc_auc"].iloc[0]
    )

    pca_gain_over_base = float(pca_best_auc_row["roc_auc"]) - float(base_row["roc_auc"])
    sw_gain_over_base = float(global_best_auc_row["roc_auc"]) - float(base_row["roc_auc"])
    sw_gain_over_pca = float(global_best_auc_row["roc_auc"]) - float(pca_best_auc_row["roc_auc"])

    doc = etree.Element(_w("document"), nsmap=NSMAP)
    body = etree.SubElement(doc, _w("body"))

    # --- Page 1 ---
    # 添付課題レポート書式に合わせ、タイトル・所属行・見出しは太字なし
    body.append(
        make_text_p(
            "情報工学実験2 【テーマ2】主成分分析による推薦性能の検証（結果報告）",
            size_pt=12.0,
            bold=False,
            jc="center",
            space_before_pt=0,
            space_after_pt=4,
            line_twips=260,
        )
    )
    body.append(
        make_text_p(
            "工学部 情報工学科　AJG24049　池宮 羽琉　提出日：2026年12月20日",
            size_pt=BODY_PT,
            bold=False,
            jc="center",
            space_before_pt=0,
            space_after_pt=10,
            line_twips=260,
        )
    )

    body.append(
        make_text_p(
            "1. 実験概要および主要結果",
            size_pt=BODY_PT,
            bold=False,
            space_before_pt=2,
            space_after_pt=4,
            line_twips=270,
            keep_next=True,
        )
    )

    setup_runs = [
        make_run(
            f"本報告では、70人×21観光地のアンケート評価データ（0-1変換後の学習行列は1が{n_train_pos}件・"
            f"0が{n_train_neg:,}件、テストデータは正例{n_test_pos}件〔{pos_rate_pct:.1f}%〕・"
            f"負例{n_test_neg}件〔{100.0 - pos_rate_pct:.1f}%〕の計{n_test}件、テスト位置は学習時すべて0）に対し、"
            "中心化のみの通常PCA（p = 0, 1, 2, 3, 4, 5, 10, 15, 20）およびk-Lines法による"
            "スイッチングPCA（K = 2〜5、シード2026、300回マルチスタート）を適用し、"
            "MAEとROC-AUCで推薦性能を評価した（微小丸め誤差10",
            size_pt=BODY_PT,
        ),
        make_run("−12", size_pt=BODY_PT, vert_align="superscript"),
        make_run(
            f"未満は0.0に丸め処理）。なお、k-Lines法の全{n_runs:,}試行（うち収束{n_converged:,}試行）は"
            f"いずれも最大反復100回以内に収束した（採用解の反復数は{iter_min}〜{iter_max}回）。"
            "手法・クラスター数ごとの分割結果と最良推薦性能を表1に、主成分数別の推移を図1・図2に示す。",
            size_pt=BODY_PT,
        ),
    ]
    body.append(
        make_paragraph(
            setup_runs,
            jc="both",
            space_before_pt=0,
            space_after_pt=6,
            line_twips=270,
            first_line_twips=210,
        )
    )

    body.append(
        make_text_p(
            "表1. 手法・クラスター数ごとの分割結果と最良推薦性能（太字は全条件中の最良値）",
            size_pt=9.5,
            bold=False,
            jc="center",
            space_before_pt=4,
            space_after_pt=3,
            line_twips=252,
            keep_next=True,
        )
    )

    # 表1: 統合テーブル（170mm）
    col_widths_mm = [50.0, 22.0, 34.0, 32.0, 32.0]
    tbl_pt = 9.5
    header_cells = [
        [make_run("手法・モデル", size_pt=tbl_pt, bold=False)],
        [
            make_run("最小 L", size_pt=tbl_pt, bold=False),
            make_run("KL", size_pt=tbl_pt, bold=False, vert_align="subscript"),
        ],
        [make_run("クラスター人数分布", size_pt=tbl_pt, bold=False)],
        [make_run("最良 MAE (p)", size_pt=tbl_pt, bold=False)],
        [make_run("最良 ROC-AUC (p)", size_pt=tbl_pt, bold=False)],
    ]

    best_mae_val = float(global_best_mae_row["mae"])
    best_auc_val = float(global_best_auc_row["roc_auc"])

    table_rows: list[list[tuple[list[etree._Element], str]]] = [
        [
            ([make_run("非パーソナライズ平均", size_pt=tbl_pt)], "left"),
            ([make_run("—", size_pt=tbl_pt)], "center"),
            ([make_run("70", size_pt=tbl_pt)], "center"),
            ([make_run(f"{float(base_row['mae']):.4f} (p=0)", size_pt=tbl_pt)], "center"),
            ([make_run(f"{float(base_row['roc_auc']):.4f} (p=0)", size_pt=tbl_pt)], "center"),
        ],
        [
            ([make_run("通常 PCA (K=1)", size_pt=tbl_pt)], "left"),
            ([make_run("—", size_pt=tbl_pt)], "center"),
            ([make_run("70", size_pt=tbl_pt)], "center"),
            (
                [
                    make_run(
                        f"{float(pca_best_mae_row['mae']):.4f} (p={int(pca_best_mae_row['components'])})",
                        size_pt=tbl_pt,
                    )
                ],
                "center",
            ),
            (
                [
                    make_run(
                        f"{float(pca_best_auc_row['roc_auc']):.4f} (p={int(pca_best_auc_row['components'])})",
                        size_pt=tbl_pt,
                    )
                ],
                "center",
            ),
        ],
    ]

    for k in (2, 3, 4, 5):
        sub = sw_df.loc[sw_df["clusters"] == k]
        obj_val = float(sub["objective"].iloc[0])
        sizes_str = str(sub["cluster_sizes"].iloc[0]).replace(";", ", ")
        b_mae = sub.loc[sub["mae"].idxmin()]
        b_auc = sub.loc[sub["roc_auc"].idxmax()]
        mae_is_best = abs(float(b_mae["mae"]) - best_mae_val) < 1e-12
        auc_is_best = abs(float(b_auc["roc_auc"]) - best_auc_val) < 1e-12
        table_rows.append(
            [
                ([make_run(f"スイッチング PCA (K={k})", size_pt=tbl_pt)], "left"),
                ([make_run(f"{obj_val:.2f}", size_pt=tbl_pt)], "center"),
                ([make_run(sizes_str, size_pt=tbl_pt)], "center"),
                (
                    [
                        make_run(
                            f"{float(b_mae['mae']):.4f} (p={int(b_mae['components'])})",
                            size_pt=tbl_pt,
                            bold=mae_is_best,
                        )
                    ],
                    "center",
                ),
                (
                    [
                        make_run(
                            f"{float(b_auc['roc_auc']):.4f} (p={int(b_auc['components'])})",
                            size_pt=tbl_pt,
                            bold=auc_is_best,
                        )
                    ],
                    "center",
                ),
            ]
        )

    body.append(make_report_table(col_widths_mm, header_cells, table_rows))

    body.append(
        make_text_p(
            f"※ 全条件中でROC-AUC最大の K={int(global_best_auc_row['clusters'])}, "
            f"p={int(global_best_auc_row['components'])} におけるMAEは"
            f"{float(global_best_auc_row['mae']):.4f}、MAE最小の "
            f"K={int(global_best_mae_row['clusters'])}, "
            f"p={int(global_best_mae_row['components'])} におけるROC-AUCは"
            f"{float(global_best_mae_row['roc_auc']):.4f}。",
            size_pt=8.5,
            jc="left",
            space_before_pt=3,
            space_after_pt=8,
            line_twips=252,
        )
    )

    result_p = (
        f"非パーソナライズ平均（MAE {float(base_row['mae']):.4f}・ROC-AUC {float(base_row['roc_auc']):.4f}）に対し、"
        f"通常PCAは p={int(pca_best_auc_row['components'])} で MAE {float(pca_best_mae_row['mae']):.4f}・"
        f"ROC-AUC {float(pca_best_auc_row['roc_auc']):.4f}（平均比 +{pca_gain_over_base:.4f}）と最良値を記録した。"
        f"スイッチングPCAでは K={int(global_best_auc_row['clusters'])}, "
        f"p={int(global_best_auc_row['components'])} で全条件中最大の "
        f"ROC-AUC {best_auc_val:.4f} を達成し、非パーソナライズ平均を +{sw_gain_over_base:.4f}、"
        f"通常PCA最良を +{sw_gain_over_pca:.4f} 上回った（K=4 では p=3〜5 で "
        f"AUC {k4_p35_min:.4f}〜{k4_p35_max:.4f} と安定して高水準）。一方、MAE最小は "
        f"K={int(global_best_mae_row['clusters'])}, p={int(global_best_mae_row['components'])} の "
        f"{best_mae_val:.4f} であった。主成分数別推移（図1・図2）を見ると、両手法とも低次元（p=1〜5）で"
        "高い性能を示す一方、p ≥ 10 では全モデルで性能が急落した。"
    )
    body.append(
        make_text_p(
            result_p,
            size_pt=BODY_PT,
            jc="both",
            space_before_pt=0,
            space_after_pt=6,
            line_twips=270,
            first_line_twips=210,
        )
    )

    body.append(
        make_figure_pair_table(
            left_img_rel="rIdImg1",
            left_img_path=graph_paths["mae"],
            left_caption="図1. 通常PCAとスイッチングPCAのMAE比較",
            right_img_rel="rIdImg2",
            right_img_path=graph_paths["roc_auc"],
            right_caption="図2. 通常PCAとスイッチングPCAのROC-AUC比較",
            img_width_mm=81.0,
        )
    )

    # --- Page Break ---
    body.append(make_page_break())

    # --- Page 2 ---
    body.append(
        make_inline_image_paragraph(
            rel_id="rIdImg3",
            doc_pr_id=3,
            name="fig3_roc_curves",
            img_path=graph_paths["roc"],
            width_mm=104.0,
            space_before_pt=2,
            space_after_pt=3,
            keep_next=True,
        )
    )
    body.append(
        make_text_p(
            "図3. ROC-AUC最良モデルのROC曲線比較（通常PCA p=2 とスイッチングPCA K=4, p=5）",
            size_pt=10.0,
            bold=False,
            jc="center",
            space_before_pt=0,
            space_after_pt=6,
            line_twips=252,
        )
    )
    body.append(
        make_text_p(
            "図3に、通常PCAの最良モデル（p=2）とスイッチングPCAの最良モデル（K=4, p=5）のROC曲線を示す。"
            "スイッチングPCA（K=4, p=5）は偽陽性率の中〜高領域を中心に通常PCAを上回る真陽性率を示しており、"
            "テストデータに対する推薦順位づけ性能の向上が視覚的にも確認できる。",
            size_pt=BODY_PT,
            jc="both",
            space_before_pt=0,
            space_after_pt=10,
            line_twips=270,
            first_line_twips=210,
        )
    )

    body.append(
        make_text_p(
            "2. 考察",
            size_pt=BODY_PT,
            bold=False,
            space_before_pt=4,
            space_after_pt=6,
            line_twips=270,
            keep_next=True,
        )
    )

    # 添付課題レポート書式に合わせ、考察の見出し部分も太字なし・インデントなし・段落間余白あり
    discussions: list[list[etree._Element]] = [
        [
            make_run(
                "(1) 主成分数 p の影響（低次元要約と過学習）："
                "通常PCA・スイッチングPCAともに低次元（p=1〜5）で嗜好の主要パターンを抽出することで"
                "非パーソナライズ平均を大きく上回った。一方、p ≥ 10 では学習行列内の未評価位置（0）まで"
                "忠実に再現して汎化性能が急落し、全クラスターで p が中心化後のランク以上に達する条件"
                "（K=3, 4 の p=20 および K=5 の p=15, 20）では完全復元によりテスト予測値が全件0.0"
                f"（MAE {k4_p20_mae:.4f}・ROC-AUC {k4_p20_auc:.4f}）へ収束した。また、ランク直前の "
                f"K=1, 2 の p=20 では最小分散成分のノイズのみが残り、ROC-AUC が0.5を下回った"
                f"（{k1_p20_auc:.4f}、{k2_p20_auc:.4f}）。",
                size_pt=BODY_PT,
            ),
        ],
        [
            make_run(
                "(2) クラスター数 K の影響（表現力と標本不足のトレードオフ）："
                "表1より、k-Lines法の目的関数値 L",
                size_pt=BODY_PT,
            ),
            make_run("KL", size_pt=BODY_PT, vert_align="subscript"),
            make_run(
                f" は K の増加に伴い単調減少（{k2_obj:.2f} → {k5_obj:.2f}）したが、"
                f"テストROC-AUCは K=4（{best_auc_val:.4f}）でピークとなり K=5（{k5_auc_best:.4f}）で低下した。"
                "K=4 では嗜好の異なるユーザ群を適切に層別できた一方、K=5 では最小クラスターが9人・10人に"
                "細分化され、各クラスター内の標本数不足により主成分推定が不安定化したと考えられる。",
                size_pt=BODY_PT,
            ),
        ],
        [
            make_run(
                "(3) 評価指標（MAEとROC-AUC）の解釈："
                f"テスト{n_test}件の正例率は{n_test_pos}/{n_test} = {pos_rate_pct:.1f}%であり、"
                f"全件を1と定数予測するだけでもMAEは{const_mae:.4f}となる。"
                "本実験の0-1型学習行列では欠測値も0として扱うため予測スコアが全体的に低めに出やすく、"
                f"全モデルでMAEが{const_mae:.4f}を上回った。さらにAUC最良（K=4, p=5）とMAE最良（K=2, p=1）は"
                "一致しないことから、0-1型共起データにおける推薦性能は順位づけ能力を測るROC-AUCを"
                "主指標として評価するのが妥当である。",
                size_pt=BODY_PT,
            ),
        ],
        [
            make_run(
                "(4) 限界と今後の課題："
                f"テスト件数が{n_test}件と少ないため、通常PCA最良とのAUC差（+{sw_gain_over_pca:.4f}）には"
                "標本変動が含まれる点、またテストAUC最大の (K, p) を直接選んでいる点には楽観性がある。"
                "さらに k-Lines法には多数の局所解が存在するため、今後は学習データ内の交差検証による"
                "条件選定と十分なテスト件数での検証を通じて有効性を確認する必要がある。",
                size_pt=BODY_PT,
            ),
        ],
    ]

    for runs in discussions:
        body.append(
            make_paragraph(
                runs,
                jc="both",
                space_before_pt=0,
                space_after_pt=6,
                line_twips=270,
            )
        )

    # Section properties: A4, margins top/bottom 18mm, left/right 20mm
    sect_pr = etree.SubElement(body, _w("sectPr"))
    pg_sz = etree.SubElement(sect_pr, _w("pgSz"))
    pg_sz.set(_w("w"), "11906")
    pg_sz.set(_w("h"), "16838")
    pg_mar = etree.SubElement(sect_pr, _w("pgMar"))
    pg_mar.set(_w("top"), str(mm_to_twips(MARGIN_TB_MM)))
    pg_mar.set(_w("right"), str(mm_to_twips(MARGIN_LR_MM)))
    pg_mar.set(_w("bottom"), str(mm_to_twips(MARGIN_TB_MM)))
    pg_mar.set(_w("left"), str(mm_to_twips(MARGIN_LR_MM)))
    pg_mar.set(_w("header"), "708")
    pg_mar.set(_w("footer"), "708")
    pg_mar.set(_w("gutter"), "0")

    return etree.tostring(doc, xml_declaration=True, encoding="UTF-8", standalone=True)


def write_docx(
    output_path: Path,
    document_xml: bytes,
    graph_paths: dict[str, Path],
) -> None:
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", build_content_types_xml())
        zf.writestr("_rels/.rels", build_root_rels_xml())
        zf.writestr("word/_rels/document.xml.rels", build_document_rels_xml())
        zf.writestr("word/styles.xml", build_styles_xml())
        zf.writestr("word/document.xml", document_xml)
        zf.write(graph_paths["mae"], "word/media/image1.png")
        zf.write(graph_paths["roc_auc"], "word/media/image2.png")
        zf.write(graph_paths["roc"], "word/media/image3.png")


def main() -> None:
    for key, path in ORIGINAL_GRAPHS.items():
        if not path.exists():
            raise FileNotFoundError(f"Original graph not found ({key}): {path}")
    pca_df, sw_df, runs_df, train_matrix, test_labels = load_experiment_data()
    document_xml = build_document_xml(
        pca_df, sw_df, runs_df, train_matrix, test_labels, ORIGINAL_GRAPHS
    )
    write_docx(OUTPUT_DOCX, document_xml, ORIGINAL_GRAPHS)
    print("Embedded original graphs:")
    for key, path in ORIGINAL_GRAPHS.items():
        with Image.open(path) as im:
            print(f"  - {key}: {path} ({im.size[0]}x{im.size[1]} px)")
    print(f"Generated docx: {OUTPUT_DOCX} ({OUTPUT_DOCX.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
