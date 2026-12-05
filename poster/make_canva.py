"""Bản poster cho Canva: thay mọi khung có công thức Office Math (Canva không đọc được) bằng ảnh PNG 300 dpi.

Cách chạy (PowerShell, trong thư mục poster):
    python -I build_poster.py                      # nếu vừa sửa code
    .\\render.ps1 -pptx "$PWD\\RanDumb_poster_24TNT.pptx" -png "$PWD\\render_300dpi.png" -w 4961 -h 7016
    python -I make_canva.py RanDumb_poster_24TNT.pptx render_300dpi.png RanDumb_poster_24TNT_canva.pptx

Ảnh được cắt từ chính bản render của PowerPoint nên công thức trông y hệt bản gốc, và được đặt đúng chỗ,
đúng thứ tự lớp của khung cũ. Các phần khác (chữ, bảng, biểu đồ, sơ đồ) giữ nguyên, vẫn sửa được.
Muốn sửa chữ trong các khung đã thành ảnh: sửa trong bản PowerPoint (hoặc build_poster.py) rồi chạy lại ba lệnh trên.
"""
import os
import sys

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.oxml.ns import qn
from pptx.util import Emu

sys.stdout.reconfigure(encoding="utf-8")
MC = "http://schemas.openxmlformats.org/markup-compatibility/2006"
MARGIN = Emu(int(0.06 * 914400))  # chừa 0,06 inch mỗi phía, phòng chữ tràn khung


def main(src, render, dst):
    prs = Presentation(src)
    slide = prs.slides[0]
    tree = slide.shapes._spTree
    im = Image.open(render).convert("RGB")
    sx, sy = im.width / prs.slide_width, im.height / prs.slide_height
    out_dir = os.path.join(os.path.dirname(os.path.abspath(dst)), "canva_eq")
    os.makedirs(out_dir, exist_ok=True)
    alts = [el for el in tree if el.tag == f"{{{MC}}}AlternateContent"]
    for k, alt in enumerate(alts):
        sp = alt.find(f"{{{MC}}}Choice").find(qn("p:sp"))
        name = sp.find(".//" + qn("p:cNvPr")).get("name")
        xfrm = sp.find(".//" + qn("a:xfrm"))
        off, ext = xfrm.find(qn("a:off")), xfrm.find(qn("a:ext"))
        x = max(0, int(off.get("x")) - MARGIN)
        y = max(0, int(off.get("y")) - MARGIN)
        w = min(prs.slide_width - x, int(ext.get("cx")) + 2 * MARGIN)
        h = min(prs.slide_height - y, int(ext.get("cy")) + 2 * MARGIN)
        box = (round(x * sx), round(y * sy), round((x + w) * sx), round((y + h) * sy))
        path = os.path.join(out_dir, f"eq_{k:02d}.png")
        im.crop(box).save(path, dpi=(300, 300))
        pic = slide.shapes.add_picture(path, x, y, w, h)
        pic.name = f"{name} (ảnh công thức)"
        el = pic._element
        tree.remove(el)
        alt.addprevious(el)  # giữ đúng thứ tự lớp
        tree.remove(alt)
        print(f"{name}: thay bằng {os.path.basename(path)} ({box[2] - box[0]}×{box[3] - box[1]} px)")
    prs.save(dst)
    left = etree.tostring(tree).count(b"AlternateContent")
    print(f"đã ghi {dst}: {len(alts)} khung công thức thành ảnh, còn {left} AlternateContent")


if __name__ == "__main__":
    main(*sys.argv[1:4])
