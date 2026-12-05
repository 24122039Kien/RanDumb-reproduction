"""Dựng phương trình gốc của PowerPoint (OMML) để công thức trên poster sửa được trong Equation Editor.

Mỗi hàm trả về một đoạn XML (chuỗi). ``display(...)`` tạo một khung chữ chỉ chứa phương trình;
``inline(...)`` tạo phương trình nằm trong câu. Khung chữ có phương trình được bọc trong
``mc:AlternateContent``: PowerPoint 2010 trở lên đọc nhánh phương trình, phần mềm cũ đọc nhánh chữ thường.
"""
import re
from xml.sax.saxutils import escape

NS_M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
NS_A = "http://schemas.openxmlformats.org/drawingml/2006/main"
NS_P = "http://schemas.openxmlformats.org/presentationml/2006/main"
NS_MC = "http://schemas.openxmlformats.org/markup-compatibility/2006"
NS_A14 = "http://schemas.microsoft.com/office/drawing/2010/main"
INK = "1A1A1A"


class Eq:
    """Một biểu thức OMML: ``xml`` để dựng phương trình, ``plain`` là bản chữ thường dự phòng."""

    def __init__(self, xml, plain):
        self.xml, self.plain = xml, plain

    def __add__(self, other):
        other = other if isinstance(other, Eq) else R(other)
        return Eq(self.xml + other.xml, self.plain + other.plain)

    def __radd__(self, other):
        return R(other) + self


def _cat(*parts):
    parts = [p if isinstance(p, Eq) else R(p) for p in parts]
    return Eq("".join(p.xml for p in parts), "".join(p.plain for p in parts))


def R(text, sty="i"):
    """Một run toán. ``sty``: ``i`` nghiêng (biến), ``p`` đứng (hàm, số, toán tử), ``b`` đậm đứng (vector)."""
    i, b = ("1", "0") if sty == "i" else ("0", "1" if sty == "b" else "0")
    mrpr = "" if sty == "i" else f'<m:rPr><m:sty m:val="{sty}"/></m:rPr>'
    xml = (f'<m:r>{mrpr}<a:rPr lang="en-US" sz="{{SZ}}" b="{b}" i="{i}"><a:solidFill><a:srgbClr val="{{COLOR}}"/></a:solidFill>'
           f'<a:latin typeface="Cambria Math"/><a:cs typeface="Cambria Math"/></a:rPr><m:t>{escape(text)}</m:t></m:r>')
    return Eq(xml, text)


def V(text):
    """Vector đậm đứng, như \\mathbf."""
    return R(text, "b")


def T(text):
    """Chữ đứng (số, toán tử, tên hàm)."""
    return R(text, "p")


def _wrap(tag, inner):
    return f"<m:{tag}>{inner}</m:{tag}>"


def sub(base, s):
    base, s = _cat(base), _cat(s)
    return Eq(_wrap("sSub", _wrap("e", base.xml) + _wrap("sub", s.xml)), f"{base.plain}_{s.plain}")


def sup(base, s):
    base, s = _cat(base), _cat(s)
    return Eq(_wrap("sSup", _wrap("e", base.xml) + _wrap("sup", s.xml)), f"{base.plain}^{s.plain}")


def subsup(base, lo, hi):
    base, lo, hi = _cat(base), _cat(lo), _cat(hi)
    return Eq(_wrap("sSubSup", _wrap("e", base.xml) + _wrap("sub", lo.xml) + _wrap("sup", hi.xml)),
              f"{base.plain}_{lo.plain}^{hi.plain}")


def frac(num, den, kind=None):
    """Phân số; ``kind="lin"`` viết thẳng hàng a/b, ``"skw"`` viết chéo."""
    num, den = _cat(num), _cat(den)
    pr = f'<m:fPr><m:type m:val="{kind}"/></m:fPr>' if kind else ""
    return Eq(_wrap("f", pr + _wrap("num", num.xml) + _wrap("den", den.xml)), f"({num.plain})/({den.plain})")


def sqrt(e):
    e = _cat(e)
    return Eq(_wrap("rad", '<m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/>' + _wrap("e", e.xml)), f"√({e.plain})")


def delim(*parts, left="(", right=")"):
    e = _cat(*parts)
    pr = f'<m:dPr><m:begChr m:val="{escape(left)}"/><m:endChr m:val="{escape(right)}"/></m:dPr>'
    return Eq(_wrap("d", pr + _wrap("e", e.xml)), f"{left}{e.plain}{right}")


def nary(op, lo, hi, body):
    lo, body = _cat(lo), _cat(body)
    hide = '<m:supHide m:val="1"/>' if hi is None else ""
    hi_xml = "<m:sup/>" if hi is None else _wrap("sup", _cat(hi).xml)
    pr = f'<m:naryPr><m:chr m:val="{op}"/><m:limLoc m:val="undOvr"/>{hide}</m:naryPr>'
    return Eq(_wrap("nary", pr + _wrap("sub", lo.xml) + hi_xml + _wrap("e", body.xml)), f"{op}_{lo.plain} {body.plain}")


def func(name, arg):
    name = name if isinstance(name, Eq) else T(name)
    arg = _cat(arg)
    return Eq(_wrap("func", _wrap("fName", name.xml) + _wrap("e", arg.xml)), f"{name.plain} {arg.plain}")


def limlow(e, lim):
    e, lim = _cat(e), _cat(lim)
    return Eq(_wrap("limLow", _wrap("e", e.xml) + _wrap("lim", lim.xml)), f"{e.plain}_{lim.plain}")


def hat(e):
    e = _cat(e)
    return Eq(_wrap("acc", '<m:accPr><m:chr m:val="̂"/></m:accPr>' + _wrap("e", e.xml)), f"{e.plain}̂")


def cat(*parts):
    return _cat(*parts)


# ------------------------------------------------------------------ toán trong câu: cú pháp gọn giữa hai dấu $
_TOKEN = re.compile(r"([A-Za-zα-ωΑ-Ωϕ]+|.)([_^](?:\{[^}]*\}|.))?([_^](?:\{[^}]*\}|.))?")


def _atom(tok, in_script=False):
    if tok.isalpha() and len(tok) > 1 and not in_script:
        return T(tok)  # tên hàm nhiều chữ cái: chữ đứng, như \mathrm
    if tok.isalpha():
        return cat(*[R(c) for c in tok])
    if tok in "0123456789,.":
        return T(tok)
    return T(tok)


def parse_inline(src):
    """``μ_c``, ``β^{G-g_t}``, ``O(D^2)``, ``tr(S)/D`` ... -> Eq. Chữ đơn nghiêng, tên nhiều chữ đứng."""
    out = Eq("", "")
    for m in _TOKEN.finditer(src):
        base, s1, s2 = m.groups()
        if base.isspace():  # PowerPoint tự giãn quanh toán tử, không giữ khoảng trắng gõ tay
            continue
        e = _atom(base)
        scripts = [s for s in (s1, s2) if s]
        lo = next((s for s in scripts if s[0] == "_"), None)
        hi = next((s for s in scripts if s[0] == "^"), None)
        body = lambda s: parse_script(s[2:-1] if s[1] == "{" else s[1:])  # noqa: E731
        if lo and hi:
            e = subsup(e, body(lo), body(hi))
        elif lo:
            e = sub(e, body(lo))
        elif hi:
            e = sup(e, body(hi))
        out = out + e
    return out


def parse_script(src):
    return cat(*[_atom(ch, in_script=True) for ch in src]) if src else Eq("", "")


# ------------------------------------------------------------------ chèn vào slide
def _render(eq, size, color):
    return eq.xml.replace("{SZ}", str(int(size * 100))).replace("{COLOR}", color)


def math_inline_xml(eq, size, color=INK):
    """Phần tử ``a14:m`` chứa một phương trình nằm trong câu."""
    return f'<a14:m xmlns:a14="{NS_A14}"><m:oMath xmlns:m="{NS_M}">{_render(eq, size, color)}</m:oMath></a14:m>'


def math_para_xml(eq, size, color=INK, align="left"):
    jc = {"left": "left", "center": "center", "right": "right"}[align]
    return (f'<a14:m xmlns:a14="{NS_A14}"><m:oMathPara xmlns:m="{NS_M}"><m:oMathParaPr><m:jc m:val="{jc}"/></m:oMathParaPr>'
            f'<m:oMath>{_render(eq, size, color)}</m:oMath></m:oMathPara></a14:m>')


def wrap_alternate(sp_choice_xml, sp_fallback_xml):
    """Bọc hai phiên bản của một khung chữ trong mc:AlternateContent."""
    return (f'<mc:AlternateContent xmlns:mc="{NS_MC}"><mc:Choice xmlns:a14="{NS_A14}" Requires="a14">{sp_choice_xml}'
            f'</mc:Choice><mc:Fallback>{sp_fallback_xml}</mc:Fallback></mc:AlternateContent>')
