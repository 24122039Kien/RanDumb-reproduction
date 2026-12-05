"""Dựng poster A2 dọc (một slide pptx) cho phần tái lập + phản biện RanDumb.

Mọi chữ trên poster sửa được trong PowerPoint:
- chữ nằm trong khung chữ thường;
- công thức là phương trình gốc của PowerPoint (OMML, xem omml.py), bấm vào là sửa trong Equation Editor;
- hình là biểu đồ gốc của PowerPoint (dữ liệu nằm trong bảng tính nhúng, sửa bằng Edit Data).
Mọi con số được tính từ CSV qua data.py.
python -I build_poster.py  ->  RanDumb_poster_24TNT.pptx
"""
import os
import re
import sys

from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_MARKER_STYLE, XL_TICK_MARK
from pptx.enum.dml import MSO_LINE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402
import omml as om  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
OUT = os.path.join(data.HERE, "RanDumb_poster_24TNT.pptx")

# Bảng màu trầm: xanh navy, đỏ sẫm, xám; không dùng màu pastel hay gradient
NAVY, RED = RGBColor(0x1E, 0x33, 0x54), RGBColor(0x8C, 0x15, 0x15)
INK, MUTED, WHITE = RGBColor(0x1A, 0x1A, 0x1A), RGBColor(0x55, 0x55, 0x55), RGBColor(0xFF, 0xFF, 0xFF)
GRAYLINE, LIGHT = RGBColor(0x8A, 0x8A, 0x8A), RGBColor(0xC8, 0xC8, 0xC8)
PANEL, PANEL_RED = RGBColor(0xF3, 0xF4, 0xF6), RGBColor(0xF6, 0xF1, 0xF0)
FONT, MATH = "Calibri", "Cambria Math"
MEMBERS = [("Nguyễn Đỗ Bảo Kiên", "24122039"), ("Phạm Hoàng Hải Đăng", "24122030"), ("Phan Nguyễn Gia Huy", "24122035")]

W_IN, H_IN = 420 / 25.4, 594 / 25.4  # A2 dọc
M = 0.6
CW = W_IN - 2 * M
GAP = 0.35
BODY = 19


def vn(x, nd=1):
    """Số kiểu Việt Nam: dấu phẩy thập phân, dấu chấm hàng nghìn."""
    s = f"{x:,.{nd}f}"
    return s.replace(",", "\0").replace(".", ",").replace("\0", ".")


def sgn(x, nd=2):
    return ("+" if x >= 0 else "−") + vn(abs(x), nd)


# ------------------------------------------------------------------ khung chữ (toán viết giữa hai dấu $)
_MATH_JOBS = {}  # mã đánh dấu -> (Eq, cỡ chữ, màu, kiểu)


def _marker(eq, size, color, kind):
    key = len(_MATH_JOBS)
    _MATH_JOBS[key] = (eq, size, color, kind)
    return f"{key}"


def text(slide, x, y, w, h, paras, size=BODY, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         spacing=1.05, after=6, name=None):
    """paras: list đoạn; mỗi đoạn là str hoặc list run (str hoặc (str, dict)). Toán trong câu viết giữa hai dấu $."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    if fill_text(tb, paras, size, color, bold, align, anchor, spacing, after):
        _to_math_shape(tb)
    return tb


def fill_text(shape, paras, size=BODY, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, spacing=1.05,
              after=6, margin=0.0):
    """Ghi chữ vào khung chữ của một shape (text box hoặc khối). Trả về True nếu có toán (cần _to_math_shape)."""
    tf = shape.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(margin)
    tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    if isinstance(paras, (str, tuple)):
        paras = [paras]
    has_math = False
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        p.space_after = Pt(after)
        runs = [para] if isinstance(para, (str, tuple)) else para
        for run in runs:
            t0, o = (run, {}) if isinstance(run, str) else run
            for k, part in enumerate(t0.split("$")):
                if not part:
                    continue
                r = p.add_run()
                sz, col = o.get("size", size), o.get("color", color)
                if k % 2 == 1:  # toán
                    r.text = _marker(om.parse_inline(part), sz, str(col), "inline")
                    has_math = True
                else:
                    r.text = part
                    r.font.name = FONT
                    r.font.bold = o.get("bold", bold)
                    r.font.italic = o.get("italic", False)
                r.font.size = Pt(sz)
                r.font.color.rgb = col
                if "link" in o:
                    r.hyperlink.address = o["link"]
    return has_math


def equation(slide, x, y, w, h, eq, size=21, number=None, align="center", name=None):
    """Phương trình hiển thị (sửa được trong Equation Editor), có số thứ tự căn phải như trong bài báo."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tb.name = name or "Phương trình"
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER}[align]
    r = p.add_run()
    r.text = _marker(eq, size, str(INK), "display:" + align)
    r.font.size = Pt(size)
    _to_math_shape(tb)
    if number is not None:
        text(slide, x + w, y, 0.55, h, f"({number})", size=size - 3, color=MUTED, align=PP_ALIGN.RIGHT,
             anchor=MSO_ANCHOR.MIDDLE, name=f"Số phương trình {number}")


_RUN = re.compile(r"<a:r>(?:(?!</a:r>).)*?<a:t>(\d+)</a:t></a:r>", re.S)


def _to_math_shape(tb):
    """Thay các run đánh dấu bằng phương trình OMML; bọc khung chữ trong mc:AlternateContent."""
    sp = tb._element
    xml = etree.tostring(sp, encoding="unicode")

    def choice(m):
        eq, size, color, kind = _MATH_JOBS[int(m.group(1))]
        if kind.startswith("display"):
            return om.math_para_xml(eq, size, color, kind.split(":")[1])
        return om.math_inline_xml(eq, size, color)

    def fallback(m):
        eq, size, color, _ = _MATH_JOBS[int(m.group(1))]
        return (f'<a:r><a:rPr lang="en-US" sz="{int(size * 100)}" i="1"><a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
                f'<a:latin typeface="Cambria Math"/></a:rPr><a:t>{om.escape(eq.plain)}</a:t></a:r>')

    alt = om.wrap_alternate(_RUN.sub(choice, xml), _RUN.sub(fallback, xml))
    sp.getparent().replace(sp, etree.fromstring(alt))


# ------------------------------------------------------------------ hình khối
def rect(slide, x, y, w, h, fill, name=None):
    s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False
    if name:
        s.name = name
    return s


def panel(slide, x, y, w, h, title, accent=NAVY, fill=PANEL, size=27, title_color=None, title_h=0.55):
    """Khung nền nhạt, vạch màu mảnh ở cạnh trên, tiêu đề đậm góc trái (kiểu poster ETH/Yale)."""
    rect(slide, x, y, w, h, fill, name=f"Khung: {title[:30]}")
    rect(slide, x, y, w, 0.07, accent, name="Vạch màu")
    text(slide, x + 0.3, y + 0.2, w - 0.6, title_h, [[(title, {"bold": True})]], size=size, color=title_color or INK,
         spacing=1.0, after=0, name=f"Tiêu đề: {title[:30]}")


def stat(slide, x, y, w, big, body, color=NAVY, big_size=34):
    text(slide, x, y, w, 0.6, [[(big, {"bold": True})]], size=big_size, color=color, spacing=1.0, after=0)
    text(slide, x, y + 0.6, w, 0.75, [body], size=13.5, spacing=1.0, after=0)


# ------------------------------------------------------------------ biểu đồ gốc
def _font(f, size, color=INK, bold=False):
    f.size = Pt(size)
    f.name = FONT
    f.bold = bold
    f.color.rgb = color


def _axis(ax, lo, hi, unit, title, size=15, grid=False):
    ax.minimum_scale, ax.maximum_scale, ax.major_unit = lo, hi, unit
    ax.has_major_gridlines = grid
    if grid:
        ax.major_gridlines.format.line.color.rgb = RGBColor(0xDD, 0xDD, 0xDD)
        ax.major_gridlines.format.line.width = Pt(0.75)
    ax.format.line.color.rgb = RGBColor(0x55, 0x55, 0x55)
    ax.major_tick_mark = XL_TICK_MARK.OUTSIDE
    ax.minor_tick_mark = XL_TICK_MARK.NONE
    _font(ax.tick_labels.font, size - 1)
    ax.has_title = True
    tf = ax.axis_title.text_frame
    tf.text = ""
    p = tf.paragraphs[0]
    for k, part in enumerate(title.split("$")):
        if not part:
            continue
        r = p.add_run()
        r.text = part
        _font(r.font, size)
        if k % 2:  # biến toán trong tiêu đề trục: chữ nghiêng Cambria Math
            r.font.name, r.font.italic = MATH, True


def _err_bars(ser, values, color):
    """Thanh sai số (±1 độ lệch chuẩn) gốc của biểu đồ, chèn vào XML của series."""
    pts = "".join(f'<c:pt idx="{i}"><c:v>{v:.6g}</c:v></c:pt>' for i, v in enumerate(values))
    lit = f'<c:numLit><c:formatCode>General</c:formatCode><c:ptCount val="{len(values)}"/>{pts}</c:numLit>'
    xml = (f'<c:errBars xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" '
           f'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><c:errDir val="y"/>'
           f'<c:errBarType val="both"/><c:errValType val="cust"/><c:noEndCap val="0"/><c:plus>{lit}</c:plus>'
           f'<c:minus>{lit}</c:minus><c:spPr><a:ln w="12700"><a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
           f'</a:ln></c:spPr></c:errBars>')
    el = etree.fromstring(xml)
    anchor = ser._element.find(qn("c:xVal"))
    if anchor is None:
        anchor = ser._element.find(qn("c:cat"))
    anchor.addprevious(el)


def _manual_layout(parent, x, y, w, h, inner=False):
    """Đặt vị trí thủ công (tỉ lệ khung biểu đồ) cho vùng vẽ hoặc chú giải."""
    lay = parent.find(qn("c:layout"))
    if lay is None:
        lay = etree.Element(qn("c:layout"))
        if parent.tag == qn("c:legend"):
            parent.find(qn("c:legendPos")).addnext(lay)
        else:
            parent.insert(0, lay)
    for ch in list(lay):
        lay.remove(ch)
    ml = etree.SubElement(lay, qn("c:manualLayout"))
    if inner:
        etree.SubElement(ml, qn("c:layoutTarget")).set("val", "inner")
    for tag in ("xMode", "yMode"):
        etree.SubElement(ml, qn(f"c:{tag}")).set("val", "edge")
    for tag, v in (("x", x), ("y", y), ("w", w), ("h", h)):
        etree.SubElement(ml, qn(f"c:{tag}")).set("val", f"{v:.4f}")


def _plot_area(ch):
    return ch._chartSpace.find(qn("c:chart")).find(qn("c:plotArea"))


def line_chart(slide, x, y, w, h, series, xaxis, yaxis, legend=None, name="Biểu đồ"):
    """Biểu đồ đường (XY) gốc. series: dict(name, x, y, err, color, marker, dash, labels={idx: (chữ, vị trí)})."""
    cd = XyChartData()
    for s in series:
        ser = cd.add_series(s["name"])
        for xv, yv in zip(s["x"], s["y"]):
            ser.add_data_point(float(xv), float(yv))
    gf = slide.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    gf.name = name
    ch = gf.chart
    ch.font.name, ch.font.size = FONT, Pt(14)
    for ser, s in zip(ch.plots[0].series, series):
        ser.smooth = False
        ln = ser.format.line
        ln.color.rgb, ln.width = s["color"], Pt(2.5)
        if s.get("dash"):
            ln.dash_style = MSO_LINE.DASH
        ser.marker.style, ser.marker.size = s["marker"], 9
        ser.marker.format.fill.solid()
        ser.marker.format.fill.fore_color.rgb = s["color"]
        ser.marker.format.line.color.rgb = WHITE
        if s.get("err") is not None:
            _err_bars(ser, list(s["err"]), str(s["color"]))
        for idx, (lab, pos) in (s.get("labels") or {}).items():
            dl = ser.points[idx].data_label
            dl.has_text_frame = True
            dl.text_frame.text = lab
            _font(dl.text_frame.paragraphs[0].runs[0].font, 14.5, INK, True)
            dl.position = pos
    _axis(ch.category_axis, *xaxis)
    _axis(ch.value_axis, *yaxis, grid=True)
    ch.has_legend = legend is not None
    if legend is not None:
        ch.legend.include_in_layout = False
        ch.legend.position = XL_LEGEND_POSITION.RIGHT
        _font(ch.legend.font, 14)
        _manual_layout(ch.legend._element, *legend)
    _manual_layout(_plot_area(ch), 0.18, 0.04, 0.79, 0.72, inner=True)
    return gf


def bar_chart(slide, x, y, w, h, categories, series, ymax, name="Biểu đồ cột"):
    """Biểu đồ cột nhóm gốc. series: dict(name, values, err, color, labels, bold)."""
    cd = CategoryChartData()
    cd.categories = categories
    for s in series:
        cd.add_series(s["name"], [float(v) for v in s["values"]])
    gf = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    gf.name = name
    ch = gf.chart
    ch.font.name, ch.font.size = FONT, Pt(13)
    plot = ch.plots[0]
    plot.gap_width, plot.overlap = 55, -8
    for ser, s in zip(plot.series, series):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = s["color"]
        ser.invert_if_negative = False
        if s.get("err") is not None:
            _err_bars(ser, list(s["err"]), "1A1A1A")
        for i, lab in enumerate(s["labels"]):
            dl = ser.points[i].data_label
            dl.has_text_frame = True
            dl.text_frame.text = lab
            _font(dl.text_frame.paragraphs[0].runs[0].font, 12.5, INK if s.get("bold") else MUTED, s.get("bold", False))
            dl.position = XL_LABEL_POSITION.OUTSIDE_END
    va = ch.value_axis
    va.minimum_scale, va.maximum_scale, va.major_unit = 0, ymax, 25
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor(0xDD, 0xDD, 0xDD)
    va.format.line.fill.background()
    _font(va.tick_labels.font, 12.5)
    va.has_title = True
    va.axis_title.text_frame.text = "Độ chính xác (%)"
    _font(va.axis_title.text_frame.paragraphs[0].runs[0].font, 13.5)
    ca = ch.category_axis
    ca.format.line.color.rgb = RGBColor(0x55, 0x55, 0x55)
    _font(ca.tick_labels.font, 11.5)
    ca.major_tick_mark = XL_TICK_MARK.NONE
    ch.has_legend = True
    ch.legend.position = XL_LEGEND_POSITION.TOP
    ch.legend.include_in_layout = False
    _font(ch.legend.font, 13.5)
    _manual_layout(ch.legend._element, 0.5, 0.0, 0.48, 0.1)
    _manual_layout(_plot_area(ch), 0.1, 0.1, 0.89, 0.76, inner=True)
    return gf


# ------------------------------------------------------------------ số liệu (đều từ CSV)
def numbers():
    n = {}
    n["e1"] = data.e1()
    e8a = data.pd.read_csv(os.path.join(data.REPO, "Docs", "e1-e8-A", "summary.csv")).drop_duplicates("name").set_index("name")
    n["e8a_c10"] = e8a.loc["E8-A-cifar10-D25000-zscore-gscale-seed0"]
    n["e8a_c100"] = e8a.loc["E8-A-cifar100-D25000-zscore-gscale-seed0"]
    mg = data.e2_margins()
    n["e2_wins"], n["e2_pairs"] = int((mg["margin"] > 0).sum()), len(mg)
    n["e2_min"], n["e2_max"] = mg["margin"].min(), mg["margin"].max()
    n["e2"] = {(r.dataset, r.backbone, r.method): r._asdict() for r in data.e2().itertuples(index=False)}
    n["e9"] = data.e9()
    ptxt = open(os.path.join(data.HERE, "data", "paper.txt"), encoding="utf-8").read()
    m = re.search(r"Random vs\. Learned Representations\nV AE-GC ([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+)\n", ptxt)
    assert m, "không tìm thấy dòng VAE-GC trong Bảng 1"
    n["vae_gc"] = dict(zip(["mnist", "cifar10", "cifar100", "mini-imagenet"], map(float, m.groups())))
    dr = data.drift_runs().set_index("name")
    n["stream"] = dr.loc["Emp-drift-cifar10-none-seed0"]
    e8b = data.e8b()
    n["batch"] = e8b[(e8b.dataset == "cifar10") & (e8b.dim == 5000) & (e8b.shrink == "oas") & (e8b.lam_mode == "fixed")].iloc[0]
    n["drift"] = data.drift_curve("concept")
    assert (n["drift"]["n_seeds"] == 3).all()
    n["drift_n"] = len(dr)
    n["shift_ids"] = data.shift_run_ids()
    for t in ("translate_edge", "rotate"):
        c = data.shift_curve(t)
        assert (c["count"] == 3).all()
        n[t] = c
    ld = data.lambda_d()
    piv = ld.pivot_table(index=["dataset", "dim"], columns="lam_mode", values="final_accuracy")
    n["lamd_gap"] = {ds: piv.loc[(ds, 25000), "relative"] - piv.loc[(ds, 25000), "fixed"] for ds in ("cifar10", "cifar100")}
    aug = data.shiftaug_runs()
    n["aug"] = aug
    if aug is not None:
        n["aug_ids"] = aug.groupby("seed")["wandb_url"].first().str.rsplit("/", n=1).str[-1].to_dict()
        n["aug_eff"] = {k: data.shiftaug_effect("translate_edge", float(k)) for k in (0, 4, 8)}
        n["aug_rot15"] = data.shiftaug_effect("rotate", 15.0)
        assert {e["count"] for e in (*n["aug_eff"].values(), n["aug_rot15"])} == {3}
        for t in ("translate_edge", "rotate"):
            n[f"aug_{t}"] = data.shiftaug_curve(t)
    return n


def id_links(ids):
    runs = []
    for i, sd in enumerate(sorted(ids)):
        runs.append((ids[sd], {"link": data.run_url(ids[sd])}))
        if i < len(ids) - 1:
            runs.append((", ", {}))
    return runs


G = lambda grp: {"link": data.group_url(grp)}  # noqa: E731


# ------------------------------------------------------------------ các công thức (OMML, sửa được)
def phi(arg=None):
    return om.cat(om.R("ϕ"), om.delim(arg if arg is not None else om.V("x")))


def mu_c():
    return om.sub(om.R("μ"), om.R("c"))


def _sum_lo():
    return om.cat(om.R("t"), om.T(": "), om.sub(om.R("y"), om.R("t")), om.T("="), om.R("c"))


def _weight():
    return om.sup(om.R("β"), om.cat(om.R("G"), om.T("−"), om.sub(om.R("g"), om.R("t"))))


EQ = {
    "rff": om.cat(phi(), om.T("="), om.sqrt(om.frac(om.T("2"), om.R("D"), kind="lin")),
                  om.func("cos", om.delim(om.R("W"), om.V("x"), om.T("+"), om.V("b")))),
    "stats": om.cat(mu_c(), om.T("←"), mu_c(), om.T("+"), om.frac(om.T("1"), om.sub(om.R("n"), om.R("c"))),
                    om.delim(om.R("ϕ"), om.T("−"), mu_c()), om.T(", "), om.R("A"), om.T("←"), om.R("A"),
                    om.T("+"), om.R("ϕ"), om.sup(om.R("ϕ"), om.T("⊤"))),
    "predict": om.cat(om.hat(om.R("y")), om.T("="),
                      om.func(om.limlow(om.T("arg min"), om.R("c")),
                              om.cat(om.sup(om.delim(om.R("ϕ"), om.T("−"), mu_c()), om.T("⊤")),
                                     om.sup(om.delim(om.T("OAS"), om.delim(om.hat(om.T("Σ"))), om.T("+"), om.R("λ"), om.R("I")),
                                            om.T("−1")),
                                     om.delim(om.R("ϕ"), om.T("−"), mu_c())))),
    "suff": om.cat(mu_c(), om.T("="), om.frac(om.T("1"), om.sub(om.R("n"), om.R("c"))),
                   om.nary("∑", _sum_lo(), None, phi(om.sub(om.V("x"), om.R("t")))), om.T(",  "), om.R("A"), om.T("="),
                   om.nary("∑", om.R("t"), None, om.cat(phi(om.sub(om.V("x"), om.R("t"))),
                                                         om.sup(phi(om.sub(om.V("x"), om.R("t"))), om.T("⊤"))))),
    "decay": om.cat(mu_c(), om.T("="),
                    om.frac(om.nary("∑", _sum_lo(), None, om.cat(_weight(), om.R("ϕ"), om.delim(om.sub(om.V("x"), om.R("t"))))),
                            om.nary("∑", _sum_lo(), None, _weight()))),
    "kernel": om.cat(om.sup(phi(), om.T("⊤")), phi(om.V("x′")), om.T("≈"),
                     om.func("exp", om.delim(om.T("−"), om.R("γ"),
                                             om.subsup(om.delim(om.V("x"), om.T("−"), om.V("x′"), left="‖", right="‖"),
                                                       om.T("2"), om.T("2"))))),
}


# ------------------------------------------------------------------ ảnh, mũi tên, bảng (đều là đối tượng gốc của PowerPoint)
ARROW = RGBColor(0x8E, 0x93, 0x9A)
ROWALT = RGBColor(0xF1, 0xF2, 0xF4)
# sơ đồ phương pháp
LINE_DARK = RGBColor(0x33, 0x33, 0x33)
CONV, CONV_LINE = RGBColor(0xEC, 0xEC, 0xEC), RGBColor(0x70, 0x70, 0x70)
DOWN, DOWN_LINE = RGBColor(0xE6, 0xDD, 0xD0), RGBColor(0x8C, 0x7B, 0x66)
RFF_FILL, STATS_FILL, LDA_FILL = RGBColor(0xE4, 0xE8, 0xEF), RGBColor(0xD3, 0xDA, 0xE6), RGBColor(0xBF, 0xC9, 0xDA)
STAGES = 10  # số giai đoạn của luồng trong notebook 05
PAPER_URL = ("https://proceedings.neurips.cc/paper_files/paper/2024/hash/"
             "4309616aaed8e848009bc4a7ef73b493-Abstract-Conference.html")  # trang chính thức, như README của repo
LOGO_W = 2.6  # logo trường (img/logo_hcmus.png, tỉ lệ 1200 × 985), góc phải phần tiêu đề


def img(name):
    return os.path.join(data.HERE, "img", f"{name}.png")


def picture(slide, name, x, y, w, h=None, name_=None):
    """Ảnh CIFAR-10 (tạo bởi illustrations.py), viền mảnh."""
    pic = slide.shapes.add_picture(img(name), Inches(x), Inches(y), Inches(w), Inches(h or w))
    pic.name = name_ or f"Ảnh {name}"
    pic.line.color.rgb = RGBColor(0xBB, 0xBB, 0xBB)
    pic.line.width = Pt(0.75)
    return pic


def block(slide, x, y, w, h, fill, paras, size=15.5, line=None, name=None, color=INK, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    """Khối bo góc có chữ ở giữa (chữ nằm trong khung chữ riêng để viết được toán)."""
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb, s.line.width = line, Pt(1.25)
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = 0.14
    s.name = name or "Khối"
    if paras and fill_text(s, paras, size, color, False, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE, 1.0, 0, margin=0.04):
        _to_math_shape(s)
    return s


def arrow(slide, x, y, w, h=0.26, color=ARROW, left=False, label=None, label_size=13.5, name="Mũi tên"):
    s = slide.shapes.add_shape(MSO_SHAPE.LEFT_ARROW if left else MSO_SHAPE.RIGHT_ARROW,
                               Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = color
    s.line.fill.background()
    s.shadow.inherit = False
    s.name = name
    if label:
        tf = s.text_frame
        tf.margin_top = tf.margin_bottom = 0
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = label
        _font(r.font, label_size, WHITE, True)
    return s


def table(slide, x, y, col_w, rows, row_h=0.37, size=14.5, name="Bảng", header_rows=1, merges=()):
    """Bảng gốc. rows: list hàng; mỗi ô là str hoặc list run (str, dict). Hàng tiêu đề nền teal chữ trắng."""
    gf = slide.shapes.add_table(len(rows), len(col_w), Inches(x), Inches(y), Inches(sum(col_w)), Inches(row_h * len(rows)))
    gf.name = name
    tbl = gf.table
    tbl.first_row = False
    tbl.horz_banding = False
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for (r0, c0), (r1, c1) in merges:
        tbl.cell(r0, c0).merge(tbl.cell(r1, c1))
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        head = i < header_rows
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            if cell.is_spanned:
                continue
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if head else (WHITE if (i - header_rows) % 2 == 0 else ROWALT)
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.01)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            for run in ([val] if isinstance(val, (str, tuple)) else val):
                t0, o = (run, {}) if isinstance(run, str) else run
                r = p.add_run()
                r.text = t0
                _font(r.font, o.get("size", size), WHITE if head else o.get("color", INK), head or o.get("bold", False))
                if "link" in o:
                    r.hyperlink.address = o["link"]
    return gf


def link(parent, x1, y1, x2, y2, color=LINE_DARK, width=1.5, head=True, dash=False, name="Đường nối"):
    """Đường thẳng gốc (connector), có đầu mũi tên tam giác ở điểm cuối."""
    c = parent.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.name = name
    c.line.color.rgb = color
    c.line.width = Pt(width)
    if dash:
        c.line.dash_style = MSO_LINE.DASH
    if head:
        etree.SubElement(c.line._get_or_add_ln(), qn("a:tailEnd"), type="triangle", w="med", len="med")
    return c


def skip_arc(parent, x1, x2, y_base, rise, color=LINE_DARK, dash=False, name="Skip connection"):
    """Nửa elip phía trên nối x1 -> x2 tại y_base, cao rise; mũi tên ở đầu phải (residual connection)."""
    s = parent.shapes.add_shape(MSO_SHAPE.ARC, Inches(x1), Inches(y_base - rise), Inches(x2 - x1), Inches(2 * rise))
    s.adjustments[0], s.adjustments[1] = 108.0, 0.0  # góc 180° -> 0°, đi qua đỉnh
    s.fill.background()
    s.shadow.inherit = False
    s.line.color.rgb = color
    s.line.width = Pt(1.25)
    if dash:
        s.line.dash_style = MSO_LINE.ROUND_DOT
    etree.SubElement(s.line._get_or_add_ln(), qn("a:tailEnd"), type="triangle", w="sm", len="sm")
    s.name = name
    return s


def vtext(parent, cx, cy, length, thick, paras, size, color=INK, name="Chữ dọc"):
    """Khung chữ xoay 270° (đọc từ dưới lên), tâm tại (cx, cy)."""
    tb = text(parent, cx - length / 2, cy - thick / 2, length, thick, paras, size=size, color=color,
              align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, spacing=1.0, after=0, name=name)
    tb.rotation = 270
    return tb


def bar(parent, x, y, w, h, label, down=False, size=10):
    """Một layer conv: khối hẹp, chữ dọc bên trong."""
    s = block(parent, x, y, w, h, DOWN if down else CONV, [[(label, {})]], size=size,
              line=DOWN_LINE if down else CONV_LINE, shape=MSO_SHAPE.RECTANGLE, name=f"Layer {label}")
    s.line.width = Pt(1)
    s.text_frame._txBody.bodyPr.set("vert", "vert270")
    s.text_frame.word_wrap = False
    return s


def tick_x(x0, w, lo, hi, v):
    """Vị trí (inch) của giá trị v trên trục hoành của line_chart đặt tại x0, rộng w."""
    return x0 + w * (0.18 + 0.79 * (v - lo) / (hi - lo))


# ------------------------------------------------------------------ poster
def set_link_color(prs, rgb):
    """Đổi màu liên kết của theme để link trên poster cùng màu teal."""
    theme = prs.slide_master.part.part_related_by(RT.THEME)
    blob = theme.blob.decode("utf-8")
    for tag in ("hlink", "folHlink"):
        blob = re.sub(rf"<a:{tag}>.*?</a:{tag}>", f'<a:{tag}><a:srgbClr val="{rgb}"/></a:{tag}>', blob, flags=re.S)
    theme._blob = blob.encode("utf-8")


def build():
    n = numbers()
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W_IN), Inches(H_IN)
    set_link_color(prs, "1E3354")
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    # ---------- tiêu đề
    logo = slide.shapes.add_picture(img("logo_hcmus"), Inches(M + CW - LOGO_W), Inches(0.42), Inches(LOGO_W))
    logo.name = "Logo Trường ĐH Khoa học Tự nhiên"
    text(slide, M, 0.45, CW - LOGO_W - 0.3, 0.95, "Tái lập và phản biện RanDumb", size=60, bold=True, name="Tiêu đề")
    text(slide, M, 1.42, CW - LOGO_W - 0.3, 0.4,
         [[("Random Representations Outperform Online Continually Learned Representations",
            {"italic": True, "link": PAPER_URL})]],
         size=22, color=NAVY, name="Tên bài gốc")
    text(slide, M, 1.86, CW - LOGO_W - 0.3, 0.3,
         [[("Prabhu et al., NeurIPS 2024", {"link": PAPER_URL})]], size=15.5, color=MUTED, name="Trích dẫn bài gốc")
    text(slide, M, 2.2, CW - LOGO_W - 0.3, 0.36,
         [[(f"{nm} ({sid})" if i == 0 else f"   ·   {nm} ({sid})", {}) for i, (nm, sid) in enumerate(MEMBERS)]],
         size=19, name="Thành viên")

    # ---------- hàng 1: sơ đồ phương pháp (hai nhánh từ cùng một ảnh) | ba bước, tên ở trên, công thức ở dưới
    y, h = 2.82, 4.5
    panel(slide, M, y, CW, h, "Phương pháp: RanDumb bỏ hẳn representation learning của deep network")
    x0, y0 = M + 0.3, y + 0.85
    ct, cb = y0 + 0.5, y0 + 2.25           # tâm làn trên (RanDumb) và làn dưới (deep network)
    xl, xe = x0 + 1.9, x0 + 6.6            # vùng representation của hai làn
    xd, wd = x0 + 6.95, 2.0                # cột classifier tuyến tính (khung nét đứt)
    # ảnh vào và chỗ rẽ nhánh
    picture(slide, "stream_91", x0, (ct + cb) / 2 - 0.68, 1.36, name_="Ảnh vào")
    xs = x0 + 1.6
    fork = slide.shapes.add_group_shape()
    fork.name = "Rẽ nhánh"
    link(fork, x0 + 1.36, (ct + cb) / 2, xs, (ct + cb) / 2, head=False)
    link(fork, xs, ct, xs, cb, head=False)
    link(fork, xs, ct, xl, ct)
    link(fork, xs, cb, xl, cb)
    # làn trên: random projection cố định
    block(slide, xl, ct - 0.45, xe - xl, 0.9, RFF_FILL,
          [[("① Random projection (RFF)", {"bold": True, "size": 18})],
           [("xấp xỉ RBF kernel; $W$, $b$ cố định, không học", {"size": 14, "color": MUTED})]],
          line=NAVY, shape=MSO_SHAPE.RECTANGLE, name="Bước 1: Random projection")
    # làn dưới: deep network kiểu ResNet
    bw, bh, yt = 0.25, 1.0, cb - 0.5
    items = ([("7×7 conv, 64, /2", True)] + [("3×3 conv, 64", False)] * 4 + [("3×3 conv, 128, /2", True),
             ("3×3 conv, 128", False), None, ("3×3 conv, 512, /2", True)] + [("3×3 conv, 512", False)] * 3)
    g = (xe - 0.05 - xl - 11 * bw - 0.3) / 11
    net = slide.shapes.add_group_shape()
    net.name = "Deep network (ResNet)"
    cur, edges = xl, []
    for it in items:
        if it is None:
            for k in range(3):
                dot = net.shapes.add_shape(MSO_SHAPE.OVAL, Inches(cur + 0.11), Inches(cb - 0.2 + k * 0.17), Inches(0.08), Inches(0.08))
                dot.fill.solid()
                dot.fill.fore_color.rgb = LINE_DARK
                dot.line.fill.background()
                dot.name = "Dấu ba chấm"
            edges.append((cur, cur + 0.3))
            cur += 0.3 + g
            continue
        bar(net, cur, yt, bw, bh, it[0], down=it[1])
        edges.append((cur, cur + bw))
        cur += bw + g
    for (_, r), (l2, _) in zip(edges, edges[1:]):
        link(net, r, cb, l2, cb, width=1, name="Mũi tên giữa layer")

    def gap(i):  # điểm giữa khe trước phần tử i (sau phần tử cuối nếu i vượt quá)
        return (edges[i][0] + edges[i - 1][1]) / 2 if i < len(edges) else edges[-1][1] + g / 2

    for i, j, dash in ((1, 3, False), (3, 5, False), (5, 7, True), (8, 10, True), (10, 12, False)):
        skip_arc(net, gap(i), gap(j), yt, 0.32, dash=dash)
    # cột classifier tuyến tính dùng chung cho hai làn
    box = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(xd), Inches(y0 - 0.05), Inches(wd), Inches(2.85))
    box.fill.background()
    box.line.color.rgb, box.line.width, box.line.dash_style = LINE_DARK, Pt(1.25), MSO_LINE.DASH
    box.shadow.inherit = False
    box.name = "Khung classifier tuyến tính"
    block(slide, xd + 0.08, ct - 0.45, 0.85, 0.9, STATS_FILL, [[("②", {"bold": True})], [("Running", {})], [("stats", {})]],
          size=13.5, line=NAVY, shape=MSO_SHAPE.RECTANGLE, name="Bước 2: Running stats")
    block(slide, xd + 1.13, ct - 0.45, 0.79, 0.9, LDA_FILL, [[("③", {"bold": True})], [("LDA", {"bold": True})]],
          size=14.5, line=NAVY, shape=MSO_SHAPE.RECTANGLE, name="Bước 3: LDA")
    link(slide, xe, ct, xd + 0.08, ct)
    link(slide, xd + 0.93, ct, xd + 1.13, ct)
    text(slide, xd, y0 + 1.07, wd, 0.3, [[("linear classifier", {"italic": True})]], size=13, color=MUTED,
         align=PP_ALIGN.CENTER, after=0, name="Nhãn linear classifier")
    block(slide, xd + 0.3, cb - 0.4, wd - 0.6, 0.8, CONV, [[("FC", {"bold": True})]], size=17, line=CONV_LINE,
          shape=MSO_SHAPE.RECTANGLE, name="FC")
    link(slide, edges[-1][1], cb, xd + 0.3, cb)
    text(slide, edges[-1][1] + 0.02, cb - 0.42, 0.36, 0.38, ["avg", "pool"], size=10, color=MUTED, align=PP_ALIGN.CENTER, spacing=0.9,
         after=0, name="Nhãn avg pool")
    # tên hai làn, chữ dọc như hình của bài
    vtext(slide, xd + wd + 0.25, ct, 1.6, 0.4, [[("RanDumb", {"bold": True})]], 19, color=NAVY, name="Tên làn RanDumb")
    vtext(slide, xd + wd + 0.25, cb, 1.8, 0.4, [[("Deep network", {"bold": True})]], 19, name="Tên làn deep network")
    arrow(slide, xl, y0 + 2.9, xd + wd - xl, h=0.36, color=RED, left=True,
          label="backpropagation: cập nhật mọi weight sau mỗi batch", label_size=13, name="Backpropagation")
    text(slide, x0, y0 + 3.33, 9.4, 0.3,
         [[("RanDumb: ", {"bold": True, "color": NAVY}),
           ("one pass, không backpropagation, không replay buffer; bộ nhớ $O(D^2)$ không tăng theo số ảnh.", {})]],
         size=14.5, color=MUTED, after=0, name="Ghi chú RanDumb")
    # cột phải: mỗi bước một khối, tên bước ở trên, công thức ở dưới
    xr = x0 + 9.75
    wr = M + CW - 0.3 - xr
    rect(slide, xr - 0.25, y + 0.85, 0.02, h - 1.1, LIGHT, name="Vạch chia")
    steps = [("① Random projection (RFF)", "rff", 17.5, [("$W_{ij}∼N(0,2γ)$, $b_j∼U[0,2π]$ sample một lần rồi cố định", {})]),
             ("② Running stats", "stats", 17.5, [("$n_c$: số mẫu đã thấy của class $c$; $A$: tổng $ϕϕ^⊤$", {})]),
             ("③ LDA classifier", "predict", 16.5, [("OAS shrinkage: kéo covariance $Σ$ về đường chéo", {})])]
    for k, (title, key, sz, cap) in enumerate(steps):
        yy = y + 0.82 + k * 1.21
        text(slide, xr, yy, wr, 0.32, [[(title, {"bold": True})]], size=17, color=NAVY, after=0, name=f"Tên bước {k + 1}")
        equation(slide, xr + 0.15, yy + 0.33, wr - 0.15, 0.56, EQ[key], size=sz, align="left", name=f"Phương trình {k + 1}")
        text(slide, xr + 0.15, yy + 0.9, wr - 0.15, 0.27, [cap], size=13, color=MUTED, after=0, name=f"Chú thích {k + 1}")

    # ---------- hàng 2: ba điểm mạnh (tính mới, tính hữu ích), mỗi điểm: lập luận + bằng chứng
    y, h = 7.62, 4.35
    panel(slide, M, y, CW, h, "Điểm mạnh: tính mới và tính hữu ích của bài, kiểm chứng bằng phần tái lập")
    e1 = n["e1"].set_index("dataset")
    vae = n["vae_gc"]
    names = {"mnist": "MNIST", "cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "mini-imagenet": "miniImageNet",
             "cub": "CUB-200", "imagenet-r": "ImageNet-R", "imagenet-a": "ImageNet-A"}
    sg = 0.45
    sw_ = (CW - 0.6 - 2 * sg) / 3
    sx = [M + 0.3 + j * (sw_ + sg) for j in range(3)]
    for j in (1, 2):
        rect(slide, sx[j] - sg / 2, y + 0.85, 0.02, h - 1.05, LIGHT, name=f"Vạch chia điểm mạnh {j}")
    heads = ["Điểm mạnh 1 · Không học vẫn thắng học online",
             "Điểm mạnh 2 · One pass mà chính xác như batch",
             "Điểm mạnh 3 · Dùng ngay trên pretrained model"]
    args = [[("Tính mới: ", {"bold": True}),
             ("cùng classifier, chỉ thay representation học online (VAE-GC) bằng RFF ngẫu nhiên mà accuracy "
              "cao hơn: representation học online hiện nay chưa hiệu quả.", {})],
            [("Hữu ích: ", {"bold": True}),
             ("$μ_c$, $A$ là tổng theo mẫu, không phụ thuộc thứ tự, nên một lượt qua stream cho đúng nghiệm học "
              "batch; không replay buffer, bộ nhớ không tăng theo stream.", {})],
            [("Hữu ích: ", {"bold": True}),
             ("thay NCM bằng LDA ở bước ③ (covariance chung $Σ$) để khử tương quan giữa các chiều; "
              "không fine-tune, không prompt, vẫn one pass.", {})]]
    for j in range(3):
        text(slide, sx[j], y + 0.8, sw_, 0.32, [[(heads[j], {"bold": True})]], size=16.5, color=NAVY, after=0,
             name=f"Tên điểm mạnh {j + 1}")
        text(slide, sx[j], y + 1.15, sw_, 0.72, [args[j]], size=13.5, spacing=1.0, after=0, name=f"Lập luận điểm mạnh {j + 1}")
    ye = y + 1.98  # hàng bằng chứng
    # (1) random vs learned: VAE-GC (bài) và RanDumb (bài, nhóm)
    dss = ["mnist", "cifar10", "cifar100", "mini-imagenet"]
    rows = [["Dataset", "Bài báo", "", "Nhóm, 3 seed", "Nhóm −"], ["", "VAE-GC", "RanDumb", "RanDumb", "VAE-GC"]]
    for ds in dss:
        r = e1.loc[ds]
        rows.append([names[ds], vn(vae[ds]), vn(r["paper"]),
                     (f"{vn(r['mean'], 2)} ± {vn(r['std'], 2)}", {"link": data.group_url("E1")}),
                     (sgn(round(r["mean"], 2) - vae[ds], 2), {"bold": True})])
    cw1 = [sw_ - 3.46, 0.72, 0.88, 1.12, 0.74]
    table(slide, sx[0], ye, cw1, rows, row_h=0.28, size=12, name="Bảng E1", header_rows=2,
          merges=[((0, 1), (0, 2)), ((0, 0), (1, 0))])
    sd_max = max(e1.loc[ds, "std"] for ds in dss)
    text(slide, sx[0], ye + 6 * 0.28 + 0.06, sw_, 0.62,
         [[("VAE-GC: Bảng 1 của bài. Nhóm: E1, std ≤ ", {}), (vn(sd_max, 2), {}),
           ("; CIFAR thấp hơn bài do config, config code gốc đạt ", {}),
           (vn(n["e8a_c10"]["team_accuracy"], 2), {"link": n["e8a_c10"]["wandb_url"]}), (" / ", {}),
           (vn(n["e8a_c100"]["team_accuracy"], 2), {"link": n["e8a_c100"]["wandb_url"]}), (" (E8-A).", {})]],
         size=12, color=MUTED, spacing=1.0, after=0, name="Chú thích E1")
    # (2) streaming = batch
    s, b = n["stream"], n["batch"]
    diff = abs(s["cumulative/acc_final"] - b["final_accuracy"])
    equation(slide, sx[1], ye, sw_, 0.66, EQ["suff"], size=16, align="left", name="Phương trình thống kê đủ")
    text(slide, sx[1], ye + 0.85, 1.35, 0.7, [[(vn(diff, 2), {"bold": True})]], size=40, color=NAVY, anchor=MSO_ANCHOR.MIDDLE,
         spacing=1.0, after=0, name="Số lệch streaming và batch")
    text(slide, sx[1] + 1.4, ye + 0.85, sw_ - 1.4, 0.7,
         [[("điểm lệch accuracy giữa streaming (", {}), (s["wandb_url"].rsplit("/", 1)[-1], {"link": s["wandb_url"]}),
           (") và batch (", {}), (b["run_id"], {"link": b["wandb_url"]}), ("); CIFAR-10, D = 5.000", {})]],
         size=13, color=MUTED, anchor=MSO_ANCHOR.MIDDLE, spacing=1.0, after=0, name="Chú thích streaming và batch")
    text(slide, sx[1], ye + 1.7, sw_, 0.5,
         [[("Nghĩa là: ", {"bold": True}),
           ("với stream dừng (stationary), RanDumb không có catastrophic forgetting, vì không có gì để quên.", {})]],
         size=13, spacing=1.0, after=0, name="Ý nghĩa điểm mạnh 2")
    # (3) bảng E2
    e2 = n["e2"]
    rows = [["Dataset", "ViT IN-1K", "", "ViT IN-21K", ""], ["", "RanDumb", "NCM", "RanDumb", "NCM"]]
    for ds in ("cifar100", "cub", "imagenet-r", "imagenet-a"):
        row = [names[ds]]
        for bb in ("in1k", "in21k"):
            pair = {m: e2[(ds, bb, m)] for m in ("randumb", "ncm")}
            best = max(pair, key=lambda m: pair[m]["final_accuracy"])
            for m in ("randumb", "ncm"):
                row.append((vn(pair[m]["final_accuracy"]), {"link": pair[m]["wandb_url"], "bold": m == best}))
        rows.append(row)
    cw2 = [sw_ - 3.5, 0.95, 0.8, 0.95, 0.8]
    table(slide, sx[2], ye, cw2, rows, row_h=0.28, size=12.5, name="Bảng E2", header_rows=2,
          merges=[((0, 1), (0, 2)), ((0, 3), (0, 4)), ((0, 0), (1, 0))])
    text(slide, sx[2], ye + 6 * 0.28 + 0.06, sw_, 0.62,
         [[("E2: features của ViT-B/16 pretrained, accuracy %. ", {}),
           (f"RanDumb thắng NCM {n['e2_wins']}/{n['e2_pairs']} cặp, ", {}),
           (f"+{vn(n['e2_min'])} đến +{vn(n['e2_max'])} điểm", G("E2")), (", giống kết luận của bài.", {})]],
         size=12, color=MUTED, spacing=1.0, after=0, name="Chú thích E2")

    # ---------- hạn chế 1: luồng đổi nhãn
    d = n["drift"]
    first, last = d.iloc[0], d.iloc[-1]
    lv = int(d["level"].max())
    y, h = 12.27, 4.9
    panel(slide, M, y, CW, h,
          f"Hạn chế 1 · Không có cơ chế quên: label đổi dần trong stream, RanDumb tụt từ {vn(first['cumulative/acc_final/mean'])} "
          f"xuống {vn(last['cumulative/acc_final/mean'])}%", accent=RED, fill=PANEL_RED, size=25, title_color=RED)
    lx, lw = M + 0.3, 5.15
    text(slide, lx, y + 0.82, lw, 0.62,
         [[("Thí nghiệm (label swap): ", {"bold": True, "color": RED}),
           (f"stream {STAGES} stage; mỗi cặp class bị swap (ví dụ mèo ↔ chó) dần đổi label cho nhau.", {})]],
         size=14.5, spacing=1.0, after=0, name="Mô tả luồng")
    stages = [0, 2, 4, 6, STAGES - 1]
    tw, tg = 0.82, (lw - 5 * 0.82) / 4
    grp = slide.shapes.add_group_shape()
    grp.name = "Dải ảnh stream label swap"
    for j, k in enumerate(stages):
        xx = lx + j * (tw + tg)
        p = k / (STAGES - 1)
        text(grp, xx - 0.1, y + 1.48, tw + 0.2, 0.25, f"stage {k + 1}", size=11.5, color=MUTED, align=PP_ALIGN.CENTER,
             after=0, name=f"Nhãn giai đoạn {k + 1}")
        picture(grp, f"drift_{j}", xx, y + 1.74, tw, name_=f"Ảnh giai đoạn {k + 1}")
        rect(grp, xx, y + 2.6, tw, 0.13, LIGHT, name="Thanh nhãn")
        if p > 0:
            rect(grp, xx, y + 2.6, tw * p, 0.13, RED, name="Thanh nhãn đổi")
        text(grp, xx - 0.1, y + 2.75, tw + 0.2, 0.25, f"{p * 100:.0f}% “chó”", size=12, align=PP_ALIGN.CENTER,
             color=RED if p > 0 else MUTED, bold=p > 0, after=0, name=f"Tỉ lệ đổi {k + 1}")
        if j < 4:
            arrow(grp, xx + tw + 0.03, y + 2.05, tg - 0.06, h=0.2)
    text(slide, lx, y + 3.08, lw, 0.84,
         [[("Lý thuyết: ", {"bold": True, "color": RED}),
           ("mọi mẫu cùng trọng số $1/n_c$ (Điểm mạnh 2). Cả stream, label “chó” có trung bình $k/9$ = 50% "
            "ảnh mèo nên $μ_{chó}≈μ_{mèo}$: LDA chỉ đoán may trong cặp. Thử ", {}),
           ("decay factor $β$", {"bold": True}), (":", {})]], size=14, spacing=1.0, after=0, name="Lập luận 1")
    equation(slide, lx, y + 3.92, lw - 1.6, 0.64, EQ["decay"], size=16, align="left", name="Phương trình quên")
    text(slide, lx + lw - 1.65, y + 3.92, 1.65, 0.64,
         [[("$g_t$: stage của mẫu $t$; RanDumb gốc: $β$ = 1", {})]], size=12, color=MUTED, anchor=MSO_ANCHOR.MIDDLE,
         spacing=1.0, after=0, name="Chú thích quên")
    text(slide, lx, y + h - 0.3, lw, 0.26,
         [[(f"CIFAR-10, D = 5.000, 3 seed, ", {}), (f"{n['drift_n']} run", G("Emp-drift")), (".", {})]],
         size=12.5, color=MUTED, after=0, name="Cấu hình 1")
    methods = [("cumulative", "RanDumb gốc (β = 1)", RED, XL_MARKER_STYLE.CIRCLE, False),
               ("decay0.5", "Decay β = 0,5", NAVY, XL_MARKER_STYLE.SQUARE, False),
               ("decay0.8", "Decay β = 0,8", GRAYLINE, XL_MARKER_STYLE.TRIANGLE, True)]
    cx = lx + lw + 0.35
    cw_ = (M + CW - 0.15 - cx) / 2
    pos = {"cumulative": XL_LABEL_POSITION.RIGHT, "decay0.5": XL_LABEL_POSITION.ABOVE, "decay0.8": XL_LABEL_POSITION.BELOW}
    for j, (metric, title) in enumerate((("acc_final", "(a) Accuracy theo label mới (cuối stream)"),
                                         ("acc_old", "(b) Accuracy theo label cũ (đầu stream)"))):
        x0c = cx + j * cw_
        text(slide, x0c + 0.15, y + 0.82, cw_ - 0.2, 0.4, [[(title, {"bold": True})]], size=16.5, name=f"Tiêu đề hình 1{'ab'[j]}")
        ser = [dict(name=label, x=d["level"], y=d[f"{key}/{metric}/mean"], err=d[f"{key}/{metric}/std"], color=color,
                    marker=marker, dash=dash,
                    labels={len(d) - 1: (vn(last[f"{key}/{metric}/mean"]), pos[key])} if j == 0 else None)
               for key, label, color, marker, dash in methods]
        line_chart(slide, x0c, y + 1.2, cw_, 3.15, ser, (0, 5.7 if j == 0 else 5.25, 1, "Số cặp class bị swap $k$"),
                   (0, 55, 10, "Accuracy (%)"), legend=(0.16, 0.52, 0.5, 0.22) if j == 1 else None,
                   name=f"Biểu đồ hạn chế 1{'ab'[j]}")
    text(slide, cx + 0.15, y + 4.35, M + CW - 0.3 - cx, 0.52,
         [[(f"Swap đủ {lv} cặp: RanDumb gốc {vn(first['cumulative/acc_final/mean'])} → {vn(last['cumulative/acc_final/mean'])}%. "
            f"Decay $β$ = 0,5 giữ {vn(last['decay0.5/acc_final/mean'])}% nhưng quên label cũ (b).", {"bold": True})],
          [("Hướng phát triển: ", {"bold": True, "color": RED}),
           ("phát hiện drift theo từng class (so $μ_c$ của stage mới với stage cũ), chỉ decay class bị drift.", {})]],
         size=15, spacing=1.0, after=0, name="Kết luận 1")

    # ---------- hạn chế 2: dịch và xoay ảnh test
    te, ro = n["translate_edge"], n["rotate"]
    tei = te.set_index(["method", "level"])["mean"]
    ret = lambda tab, m, k: 100 * tab[(m, k)] / tab[(m, 0.0)]  # noqa: E731
    y, h = 17.47, 5.13
    panel(slide, M, y, CW, h,
          f"Hạn chế 2 · Không có translation invariance: dịch ảnh 4 px, RanDumb tụt từ {vn(tei[('randumb', 0.0)])} xuống {vn(tei[('randumb', 4.0)])}%",
          accent=RED, fill=PANEL_RED, size=25, title_color=RED)
    text(slide, lx, y + 0.82, lw, 0.32, [[("Cùng một ảnh, dịch 4 px:", {"bold": True})]], size=14.5, after=0, name="Mô tả ảnh dịch")
    pw = 1.4
    pg = (lw - 3 * pw) / 2
    grp = slide.shapes.add_group_shape()
    grp.name = "Ba ảnh: gốc, dịch 4 px, chênh lệch"
    for j, (nm, cap) in enumerate((("shift_0", "ảnh gốc"), ("shift_4", "dịch 4 px"), ("shift_diff4", "chênh từng pixel"))):
        xx = lx + j * (pw + pg)
        picture(grp, nm, xx, y + 1.17, pw, name_=f"Ảnh {cap}")
        text(grp, xx - 0.1, y + 1.17 + pw + 0.03, pw + 0.2, 0.26, cap, size=13, color=MUTED, align=PP_ALIGN.CENTER,
             after=0, name=f"Chú thích {cap}")
    text(slide, lx, y + 2.9, lw, 0.55,
         [[("Mắt người: vẫn là con mèo. RBF kernel so từng pixel nên ", {}), ("‖x\u00a0−\u00a0x′‖\u00a0lớn", {"bold": True}),
           (", hai ảnh thành “khác nhau”:", {})]], size=14.5, spacing=1.0, after=0, name="Lập luận 2")
    equation(slide, lx, y + 3.5, lw, 0.55, EQ["kernel"], size=18, align="left", name="Phương trình kernel")
    cfg = [[("Đỏ, xám (06): train trên ảnh gốc, chỉ biến đổi ảnh test; 3 seed: ", {})] + id_links(n["shift_ids"])]
    if n["aug"] is not None:
        cfg.append([("Xanh (08): data augmentation, mỗi ảnh thêm 2 bản xoay ±15°, dịch ±4 px; ", {})] + id_links(n["aug_ids"]))
    text(slide, lx, y + 4.3, lw + 0.2, 0.75, cfg, size=11.5, color=MUTED, spacing=1.0, after=2, name="Cấu hình 2")
    # hàng chú giải chung cho hai hình (vẽ bằng shape, sửa được)
    items = [("RanDumb", RED, MSO_SHAPE.OVAL, False), ("NCM (pixel)", GRAYLINE, MSO_SHAPE.ISOSCELES_TRIANGLE, True)]
    if n["aug"] is not None:
        items.append(("RanDumb + data augmentation (notebook 08)", NAVY, MSO_SHAPE.RECTANGLE, False))
    lgx = cx + 0.6
    grp = slide.shapes.add_group_shape()
    grp.name = "Chú giải hình hạn chế 2"
    for label, color, mk, dash in items:
        ln = grp.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(lgx), Inches(y + 0.98), Inches(lgx + 0.5), Inches(y + 0.98))
        ln.line.color.rgb, ln.line.width = color, Pt(2.5)
        if dash:
            ln.line.dash_style = MSO_LINE.DASH
        ln.name = f"Chú giải: {label}"
        block(grp, lgx + 0.18, y + 0.91, 0.14, 0.14, color, None, shape=mk, name=f"Dấu: {label}")
        tb = text(grp, lgx + 0.58, y + 0.83, 4.6, 0.3, label, size=14.5, after=0, name=f"Chữ chú giải: {label}")
        lgx += 0.58 + 0.085 * len(label) + 0.45
    specs = [("translate_edge", te, (0, 8.3, 2, "(a) Dịch ảnh test (k, k) px, edge padding"), "shift", [0, 2, 4, 6, 8]),
             ("rotate", ro, (0, 93, 15, "(b) Xoay ảnh test (độ)"), "rot", [0, 15, 30, 45, 90])]
    ch_y, ch_h = y + 1.2, 2.65
    for j, (t, c, xax, prefix, levels) in enumerate(specs):
        x0c = cx + j * cw_
        ser = []
        for method, label, color, marker, dash in (("randumb", "RanDumb", RED, XL_MARKER_STYLE.CIRCLE, False),
                                                   ("ncm_pixel", "NCM (pixel)", GRAYLINE, XL_MARKER_STYLE.TRIANGLE, True)):
            sc = c[c["method"] == method]
            ser.append(dict(name=label, x=sc["level"], y=sc["mean"], err=sc["std"].fillna(0), color=color, marker=marker, dash=dash))
        if n["aug"] is not None:
            a = n[f"aug_{t}"]
            sa = a[a["method"] == "randumb_aug"]
            ser.append(dict(name="RanDumb + data augmentation", x=sa["level"], y=sa["mean"], err=sa["std"].fillna(0),
                            color=NAVY, marker=XL_MARKER_STYLE.SQUARE, dash=False))
        line_chart(slide, x0c, ch_y, cw_, ch_h, ser, xax, (0, 58, 10, "Accuracy (%)"), legend=None,
                   name=f"Biểu đồ hạn chế 2{'ab'[j]}")
        tw2 = 0.48
        grp = slide.shapes.add_group_shape()
        grp.name = f"Dải ảnh dưới trục hình 2{'ab'[j]}"
        for v in levels:
            xc = tick_x(x0c, cw_, xax[0], xax[1], v)
            picture(grp, f"{prefix}_{v}", xc - tw2 / 2, ch_y + ch_h + 0.03, tw2, name_=f"Ảnh mức {v}")
    if n["aug"] is not None:
        ai = {t: n[f"aug_{t}"].set_index(["method", "level"])["mean"] for t in ("translate_edge", "rotate")}
        tail = (f" Data augmentation cứu được xoay 15° (lên {vn(ai['rotate'][('randumb_aug', 15.0)])}%) "
                f"nhưng dịch 4 px chỉ lên {vn(ai['translate_edge'][('randumb_aug', 4.0)])}%.")
    else:
        tail = ""
    text(slide, cx + 0.15, ch_y + ch_h + 0.54, M + CW - 0.3 - cx, 0.75,
         [[(f"Dịch 4 px: RanDumb còn {vn(ret(tei, 'randumb', 4.0))}%, NCM (pixel) còn {vn(ret(tei, 'ncm_pixel', 4.0))}% "
            "accuracy ban đầu." + tail, {"bold": True})],
          [("Hướng phát triển: ", {"bold": True, "color": RED}),
           ("RFF trên features CNN/ViT pretrained thay vì pixel, rồi kiểm lại bằng hình (a).", {})]],
         size=14, spacing=1.0, after=0, name="Kết luận 2")

    # ---------- chân trang
    text(slide, M, 22.68, CW, 0.28,
         [[("Code: ", {"bold": True}), ("github.com/24122039Kien/RanDumb-reproduction", {"link": data.REPO_URL}),
           ("     W&B: ", {"bold": True}), ("randumb-reproduction-24TNT", {"link": data.WANDB}),
           ("     Mỗi số dẫn tới run W&B; hình vẽ từ CSV; ảnh minh họa: CIFAR-10 test set.     "
            "RFF: Rahimi & Recht 2007.  OAS: Chen và cộng sự 2010.", {})]],
         size=11.5, color=MUTED, spacing=1.0, after=0, name="Liên kết")
    rect(slide, 0, H_IN - 0.42, W_IN, 0.42, NAVY, name="Dải chân trang")
    text(slide, M, H_IN - 0.42, CW, 0.42,
         [[("Nhập môn Học máy (CSC14005)  ·  Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM  ·  Nhóm 24TNT  ·  12/2026", {"bold": True})]],
         size=15, color=WHITE, anchor=MSO_ANCHOR.MIDDLE, spacing=1.0, after=0, name="Chân trang")

    prs.save(OUT)
    print("đã ghi", OUT)


if __name__ == "__main__":
    build()
