"""Đối chiếu độc lập mọi con số trên poster với W&B (API công khai) và với paper gốc.

Không dùng data.py hay CSV: lấy summary của từng run trực tiếp từ W&B, tự tính trung bình/độ lệch chuẩn,
rồi so với chữ, bảng và dữ liệu biểu đồ nằm trong file pptx.
python -I verify_poster.py  ->  in PASS/FAIL từng mục, ghi ảnh chụp W&B vào data/wandb_snapshot.json
"""
import json
import os
import re
import statistics as st
import sys
import urllib.request
import zipfile

from lxml import etree

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
PAPER_TXT = sys.argv[1] if len(sys.argv) > 1 else None  # chữ trích từ Randumbofficial.pdf (tùy chọn)
PPTX = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "RanDumb_poster_24TNT.pptx")
ENTITY = "24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm"
PROJECT = "randumb-reproduction-24TNT"
NS = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main",
      "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
      "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
      "mc": "http://schemas.openxmlformats.org/markup-compatibility/2006",
      "c": "http://schemas.openxmlformats.org/drawingml/2006/chart",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(ok)
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))


def vn(x, nd=1):
    s = f"{x:,.{nd}f}"
    return s.replace(",", "\0").replace(".", ",").replace("\0", ".")


def sgn(x, nd=2):
    return ("+" if x >= 0 else "−") + vn(abs(x), nd)


# ------------------------------------------------------------------ W&B
Q = """query($cursor:String,$filters:JSONString){project(name:"%s",entityName:"%s"){
runs(first:100,after:$cursor,filters:$filters){pageInfo{hasNextPage endCursor}
edges{node{name displayName group state createdAt summaryMetrics}}}}}""" % (PROJECT, ENTITY)


def gql(body):
    req = urllib.request.Request("https://api.wandb.ai/graphql", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "User-Agent": "randumb-team-script"})
    return json.load(urllib.request.urlopen(req, timeout=90))


def runs_of(group):
    out, cursor = [], None
    while True:
        page = gql({"query": Q, "variables": {"cursor": cursor, "filters": json.dumps({"group": group})}})
        page = page["data"]["project"]["runs"]
        for e in page["edges"]:
            n = e["node"]
            n["summary"] = json.loads(n.pop("summaryMetrics") or "{}")
            out.append(n)
        if not page["pageInfo"]["hasNextPage"]:
            return out
        cursor = page["pageInfo"]["endCursor"]


GROUPS = ["E1", "E2", "E8", "E9", "Emp-drift", "Emp-shift", "Emp-shiftaug"]
W = {g: runs_of(g) for g in GROUPS}
BY_ID = {r["name"]: r for g in W.values() for r in g}
json.dump(W, open(os.path.join(HERE, "data", "wandb_snapshot.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("W&B:", {g: len(v) for g, v in W.items()})


def finished(group, name):
    """Các run finished có displayName = name; nếu chạy trùng thì phải cùng số."""
    return [r for r in W[group] if r["displayName"] == name and r["state"] == "finished"]


def one(group, name, key):
    rs = finished(group, name)
    assert rs, f"thiếu run {name}"
    vals = {round(r["summary"][key], 6) for r in rs}
    assert len(vals) == 1, f"{name}: run trùng cho số khác nhau {vals}"
    return rs[0]["summary"][key]


def ms(vals):
    return st.mean(vals), st.stdev(vals)


# ------------------------------------------------------------------ đọc pptx
z = zipfile.ZipFile(PPTX)
slide = etree.fromstring(z.read("ppt/slides/slide1.xml"))
for fb in slide.iter(f"{{{NS['mc']}}}Fallback"):  # chỉ đọc nhánh hiển thị trong PowerPoint
    fb.getparent().remove(fb)
rels = etree.fromstring(z.read("ppt/slides/_rels/slide1.xml.rels"))
REL = {r.get("Id"): r.get("Target") for r in rels}


def shape_text(sp):
    out = []
    for p in sp.iter(f"{{{NS['a']}}}p"):
        out.append("".join(t.text or "" for t in p.iter(f"{{{NS['a']}}}t", f"{{{NS['m']}}}t")))
    return " ".join(out)


SHAPES = {}
for sp in slide.iter(f"{{{NS['p']}}}sp"):
    nm = sp.find(".//p:cNvPr", NS).get("name")
    SHAPES.setdefault(nm, []).append(shape_text(sp))
TEXT = " ".join(t for v in SHAPES.values() for t in v)
LINKS = []  # (chữ của run có link, URL)
for h in slide.iter(f"{{{NS['a']}}}hlinkClick"):
    run = h.getparent().getparent()
    t = run.find("a:t", NS)
    LINKS.append(((t.text if t is not None else ""), REL.get(h.get(f"{{{NS['r']}}}id"))))
TABLES = []
for tbl in slide.iter(f"{{{NS['a']}}}tbl"):
    TABLES.append([[shape_text(tc) for tc in tr.findall("a:tc", NS)] for tr in tbl.findall("a:tr", NS)])


def chart_data():
    """{tên khung biểu đồ: {tên series: (x, y, err, nhãn)}}."""
    out = {}
    for gf in slide.iter(f"{{{NS['p']}}}graphicFrame"):
        ch = gf.find(".//c:chart", NS)
        if ch is None:
            continue
        name = gf.find(".//p:cNvPr", NS).get("name")
        part = "ppt/slides/" + REL[ch.get(f"{{{NS['r']}}}id")]
        part = os.path.normpath(part).replace("\\", "/")
        cx = etree.fromstring(z.read(part))
        series = {}
        for ser in cx.iter(f"{{{NS['c']}}}ser"):
            sname = ser.find("c:tx//c:v", NS).text
            num = lambda tag: [float(v.text) for v in ser.findall(f"c:{tag}//c:pt/c:v", NS)]  # noqa: E731
            err = [float(v.text) for v in ser.findall("c:errBars/c:plus//c:pt/c:v", NS)]
            labels = ["".join(t.text for t in d.iter(f"{{{NS['a']}}}t")) for d in ser.findall("c:dLbls/c:dLbl", NS)]
            series[sname] = (num("xVal"), num("yVal"), err, labels)
        out[name] = series
    return out


CHARTS = chart_data()


def has(s):
    return s in TEXT


def close(a, b, tol=1e-4):
    return all(abs(x - y) <= tol for x, y in zip(a, b)) and len(a) == len(b)


# ------------------------------------------------------------------ 1. link tới run
run_links = [(t, u) for t, u in LINKS if u and "/runs/" in u]
missing = [u for _, u in run_links if u.rsplit("/", 1)[-1] not in BY_ID]
notfin = [u for _, u in run_links if u.rsplit("/", 1)[-1] in BY_ID and BY_ID[u.rsplit("/", 1)[-1]]["state"] != "finished"]
check(f"{len(run_links)} link tới run W&B đều tồn tại và finished", not missing and not notfin, f"thiếu {missing}, chưa xong {notfin}")
grp_links = sorted({u.rsplit("/", 1)[-1] for _, u in LINKS if u and "/groups/" in u})
check("link nhóm W&B trỏ đúng nhóm có run", all(g in W and W[g] for g in grp_links), str(grp_links))

# ------------------------------------------------------------------ 2. E1 (bảng điểm mạnh 1) và paper
NAMES = {"mnist": "MNIST", "cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "mini-imagenet": "miniImageNet"}
PAPER_E1 = {"mnist": 98.3, "cifar10": 55.6, "cifar100": 28.6, "mini-imagenet": 17.7}
VAE_GC = {"mnist": 84.0, "cifar10": 42.7, "cifar100": 19.7, "mini-imagenet": 12.1}  # Bảng 1, dòng VAE-GC
e1 = TABLES[0]
sds = []
for ds, label in NAMES.items():
    accs = [one("E1", f"E1-{ds}-D25000-seed{s}", "final_accuracy") for s in range(3)]
    paper = one("E1", f"E1-{ds}-D25000-seed0", "paper_accuracy")
    m, sd = ms(accs)
    sds.append(sd)
    row = next(r for r in e1 if r[0] == label)
    exp = [label, vn(VAE_GC[ds]), vn(paper), f"{vn(m, 2)} ± {vn(sd, 2)}", sgn(round(m, 2) - VAE_GC[ds], 2)]
    check(f"E1 {label}: bảng = W&B (3 seed), paper_accuracy, VAE-GC", row == exp and abs(paper - PAPER_E1[ds]) < 1e-9 and m > VAE_GC[ds],
          f"poster {row} | W&B {exp}")
check("Điểm mạnh 1: 'std ≤ max std' của 4 dataset trong bảng", has(f"std ≤ {vn(max(sds), 2)}"), f"{max(sds):.4f}")
if PAPER_TXT:
    ptxt = open(PAPER_TXT, encoding="utf-8").read()
    check("Paper Table 1: RanDumb 98.3 / 55.6 / 28.6 / 17.7", "RanDumb (Ours) 98.3 55.6 28.6 17.7" in ptxt)
    check("Paper Table 1: VAE-GC 84.0 / 42.7 / 19.7 / 12.1, chỉ khác RanDumb ở representation",
          "Random vs. Learned Representations\nV AE-GC 84.0 42.7 19.7 12.1" in ptxt
          and "between them is their representation" in ptxt)
    check("Paper Table 3/4: TinyImageNet 11.6", re.search(r"RanDumb 98\.3 \(\+7\.5\) 55\.6 \(-2\.2\) 28\.6 \(\+5\.9\) 11\.6", ptxt) is not None)
    check("Paper: ω ~ N(0, 2γI), 25K, γ = 1.0, λ = 1e-5 cho CIFAR",
          "covariance matrix 2γI" in ptxt and "25K embedding size, γ = 1.0" in ptxt and "λ = 10−5 for CIFAR10/100" in ptxt)
    check("Paper: không nêu cách normalize ('We normalize all images')", "We normalize all images" in ptxt)
    check("Paper: một lượt, không lưu exemplar", "no storage of exemplars and requires only one pass" in ptxt)

# ------------------------------------------------------------------ 3. E2 (bảng)
e2 = TABLES[1]
DS2 = {"CIFAR-100": "cifar100", "CUB-200": "cub", "ImageNet-R": "imagenet-r", "ImageNet-A": "imagenet-a"}
margins, paper_ok = [], True
for row in e2[2:]:
    ds = DS2[row[0]]
    vals = []
    for bb in ("in1k", "in21k"):
        pair = {m: one("E2", f"E2-{ds}-{bb}-{m}-seed0", "final_accuracy") for m in ("randumb", "ncm")}
        pp = {m: one("E2", f"E2-{ds}-{bb}-{m}-seed0", "paper_accuracy") for m in ("randumb", "ncm")}
        paper_ok &= pp["randumb"] > pp["ncm"]
        margins.append(pair["randumb"] - pair["ncm"])
        vals += [vn(pair["randumb"]), vn(pair["ncm"])]
    check(f"E2 {row[0]}: bảng = W&B", row[1:] == vals, f"poster {row[1:]} | W&B {vals}")
wins = sum(m > 0 for m in margins)
check("E2: '8/8 cặp, +min đến +max điểm'", has(f"RanDumb thắng NCM {wins}/{len(margins)} cặp") and has(f"+{vn(min(margins))} đến +{vn(max(margins))} điểm"),
      f"{wins}/{len(margins)}, {min(margins):.2f}..{max(margins):.2f}")
check("E2: paper cũng cho RanDumb > NCM ở cả 8 cặp ('giống kết luận của bài')", paper_ok)
# bold đúng ô thắng
bold_ok = True
for tbl in slide.iter(f"{{{NS['a']}}}tbl"):
    rows = tbl.findall("a:tr", NS)
    if "IN-1K" not in "".join(shape_text(tc) for tc in rows[0].findall("a:tc", NS)):  # chỉ bảng E2
        continue
    for tr in rows[2:]:
        tcs = tr.findall("a:tc", NS)
        for k in (1, 3):
            b = [tc.find(".//a:rPr", NS).get("b") == "1" for tc in tcs[k:k + 2]]
            v = [float(shape_text(tc).replace(",", ".")) for tc in tcs[k:k + 2]]
            bold_ok &= b == [v[0] >= v[1], v[1] > v[0]]
check("E2: ô in đậm là ô thắng", bold_ok)

# ------------------------------------------------------------------ 4. E8-A, E9, streaming = batch
link_val = {u.rsplit("/", 1)[-1]: t for t, u in run_links}
for rid in ("xt5ndf1l", "jcimgvig"):
    check(f"E8-A {rid}: số trên poster = W&B", link_val.get(rid) == vn(BY_ID[rid]["summary"]["final_accuracy"], 2),
          f"{link_val.get(rid)} vs {BY_ID[rid]['summary']['final_accuracy']:.4f} ({BY_ID[rid]['displayName']})")
if "icae4r9o" in link_val:  # E9 chỉ kiểm khi poster còn nhắc tới
    e9 = BY_ID["icae4r9o"]
    check("E9: agreement 100% (dữ liệu tổng hợp D = 500)", e9["summary"]["agreement_pct"] == 100 and "synthetic-D500" in e9["displayName"]
          and has("100%"), e9["displayName"])
    check("E9: poster nói rõ là dữ liệu tổng hợp", has("tổng hợp"))

# ------------------------------------------------------------------ 4b. critique: điểm mạnh, hướng phát triển (yêu cầu của đề)
check("Critique: đủ 3 điểm mạnh", all(has(f"Điểm mạnh {k} ·") for k in (1, 2, 3)))
check("Critique: mỗi hạn chế có một hướng phát triển", TEXT.count("Hướng phát triển:") == 2, str(TEXT.count("Hướng phát triển:")))
frac = sum(k / 9 for k in range(10)) / 10
check("Hạn chế 1 lý thuyết: trung bình k/9 qua 10 stage = 50%", abs(frac - 0.5) < 1e-12 and has("= 50%"), f"{frac}")
d0 = abs(BY_ID["eet90gou"]["summary"]["cumulative/acc_final"] - BY_ID["fko9ubv1"]["summary"]["final_accuracy"])
check("streaming (eet90gou) và batch (fko9ubv1) lệch 0,00", has(vn(d0, 2)) and d0 < 0.005, f"{d0:.6f}")

# ------------------------------------------------------------------ 5. Hạn chế 1 (drift)
LV = [0, 1, 2, 3, 4, 5]
drift_names = [f"Emp-drift-cifar10-{'none' if k == 0 else f'concept{k}'}-seed{{s}}" for k in LV]
n_drift = len({r["displayName"] for r in W["Emp-drift"] if r["state"] == "finished"})
check(f"'{n_drift} run' drift", has(f"3 seed, {n_drift} run"), f"{n_drift}")
agg = {}
for meth in ("cumulative", "decay0.5", "decay0.8"):
    for metric in ("acc_final", "acc_old"):
        agg[(meth, metric)] = [ms([one("Emp-drift", nm.format(s=s), f"{meth}/{metric}") for s in range(3)]) for nm in drift_names]
lab = {"cumulative": "RanDumb gốc (β = 1)", "decay0.5": "Decay β = 0,5", "decay0.8": "Decay β = 0,8"}
for j, metric in enumerate(("acc_final", "acc_old")):
    ch = CHARTS[f"Biểu đồ hạn chế 1{'ab'[j]}"]
    for meth, sname in lab.items():
        x, y, err, _ = ch[sname]
        exp = agg[(meth, metric)]
        check(f"Hình 1{'ab'[j]} {sname}: x, mean, std = W&B", close(x, LV) and close(y, [m for m, _ in exp]) and close(err, [s for _, s in exp]))
labels = {sname: CHARTS["Biểu đồ hạn chế 1a"][sname][3] for sname in lab.values()}
exp_lab = {lab[m]: [vn(agg[(m, "acc_final")][-1][0])] for m in lab}
check("Nhãn số trên hình 1a (47,4 / 46,5 / 27,8) = W&B", labels == exp_lab, f"{labels}")
c0, c5 = agg[("cumulative", "acc_final")][0][0], agg[("cumulative", "acc_final")][-1][0]
d5 = agg[("decay0.5", "acc_final")][-1][0]
check("Tiêu đề và kết luận hạn chế 1 (50,2 → 27,8; 47,4)",
      has(f"RanDumb tụt từ {vn(c0)} xuống {vn(c5)}%") and has(f"RanDumb gốc {vn(c0)} → {vn(c5)}%") and has(f"giữ {vn(d5)}%"))
check("Hình 1b: decay quên label cũ (acc_old β=0,5 ở k=5 < RanDumb gốc)",
      agg[("decay0.5", "acc_old")][-1][0] < agg[("cumulative", "acc_old")][-1][0],
      f"{agg[('decay0.5', 'acc_old')][-1][0]:.2f} < {agg[('cumulative', 'acc_old')][-1][0]:.2f}")
check("Dải ảnh: tỉ lệ 'chó' = k/9 ở stage 1,3,5,7,10", all(has(f"{round(100 * k / 9)}% “chó”") for k in (0, 2, 4, 6, 9)))

# ------------------------------------------------------------------ 6. Hạn chế 2 (shift + augmentation)
ids06 = ["jk3u75x7", "qf8vbgw5", "zt3o823e"]
check("06: 3 run được link là seed 0, 1, 2", sorted(BY_ID[i]["displayName"] for i in ids06) == [f"Emp-shift-cifar10-D25000-seed{s}" for s in range(3)])
ids08 = {s: one_id for s, one_id in ((s, next(r["name"] for r in finished("Emp-shiftaug", f"Emp-shiftaug-cifar10-D25000-K2-seed{s}"))) for s in range(3))}
check("08: 3 run được link là seed 0, 1, 2 của Emp-shiftaug", all(any(u.endswith(i) for _, u in run_links) for i in ids08.values()), str(ids08))
SPEC = {"translate_edge": [0, 2, 4, 6, 8, 1, 3], "rotate": [0, 5, 10, 15, 30, 45, 90]}


def curve(ids, key, t):
    lv = sorted({int(k.rsplit("/", 1)[1]) for k in BY_ID[ids[0]]["summary"] if k.startswith(f"{key}/{t}/")})
    return lv, [ms([BY_ID[i]["summary"][f"{key}/{t}/{v}"] for i in ids]) for v in lv]


for j, t in enumerate(("translate_edge", "rotate")):
    ch = CHARTS[f"Biểu đồ hạn chế 2{'ab'[j]}"]
    for key, sname, ids in (("randumb", "RanDumb", ids06), ("ncm_pixel", "NCM (pixel)", ids06),
                            ("randumb_aug", "RanDumb + data augmentation", list(ids08.values()))):
        lv, exp = curve(ids, key, t)
        x, y, err, _ = ch[sname]
        check(f"Hình 2{'ab'[j]} {sname}: x, mean, std = W&B", close(x, lv) and close(y, [m for m, _ in exp]) and close(err, [s for _, s in exp], 1e-3))
lv, r06 = curve(ids06, "randumb", "translate_edge")
_, n06 = curve(ids06, "ncm_pixel", "translate_edge")
ret_r = 100 * r06[lv.index(4)][0] / r06[0][0]
ret_n = 100 * n06[lv.index(4)][0] / n06[0][0]
check("Tiêu đề hạn chế 2: tụt từ (ảnh gốc) xuống (dịch 4 px)", has(f"RanDumb tụt từ {vn(r06[0][0])} xuống {vn(r06[lv.index(4)][0])}%"),
      f"{r06[0][0]:.2f} → {r06[lv.index(4)][0]:.2f}")
check("Hạn chế 2: giữ 69,0% (RanDumb) và 89,2% (NCM) accuracy ban đầu ở 4 px",
      has(f"RanDumb còn {vn(ret_r)}%, NCM (pixel) còn {vn(ret_n)}% accuracy ban đầu"), f"{ret_r:.2f} / {ret_n:.2f}")
lva, ra = curve(list(ids08.values()), "randumb_aug", "rotate")
lvt, ta = curve(list(ids08.values()), "randumb_aug", "translate_edge")
check("Hạn chế 2: augmentation xoay 15° lên 47,4%, dịch 4 px lên 38,2%",
      has(f"xoay 15° (lên {vn(ra[lva.index(15)][0])}%)") and has(f"dịch 4 px chỉ lên {vn(ta[lvt.index(4)][0])}%"))
cfg = {r["displayName"]: r for r in W["Emp-shiftaug"]}
check("08: n_train_samples = 300.000 (2 bản augmentation + ảnh gốc)",
      all(BY_ID[i]["summary"]["n_train_samples"] == 300000 for i in ids08.values()))

# ------------------------------------------------------------------ 7. README và sổ theo dõi (notebook 08) đối chiếu W&B
_PARENT = os.path.dirname(HERE)  # poster/ nằm trong repo hoặc cạnh repo
REPO = (_PARENT if os.path.isdir(os.path.join(_PARENT, "src", "randumb"))
        else os.path.normpath(os.path.join(HERE, "..", "RanDumb-reproduction")))
readme = open(os.path.join(REPO, "README.md"), encoding="utf-8").read()
track = open(os.path.join(REPO, "Docs", "empirics_tracking.md"), encoding="utf-8").read()
ids06_by_seed = {int(BY_ID[i]["displayName"][-1]): i for i in ids06}


def effect(key06, t, v):
    d = [BY_ID[ids08[s]]["summary"][f"{key06}_aug/{t}/{v}"] - BY_ID[ids06_by_seed[s]]["summary"][f"{key06}/{t}/{v}"] for s in range(3)]
    return ms(d)


def pm(e, sep=","):
    m, sd = e
    return f"{'+' if m >= 0 else '−'}{vn(abs(m), 2)} ± {vn(sd, 2)}" if sep == "," else f"{m:+.2f} ± {sd:.2f}"


for t, v, label in (("rotate", 15, "xoay 15°"), ("rotate", 30, "xoay 30°"), ("translate_edge", 4, "dịch 4 px"), ("translate_edge", 0, "ảnh sạch")):
    e = effect("randumb", t, v)
    check(f"README: hiệu ứng augmentation {label} = W&B ({pm(e)})", pm(e) in readme)
    check(f"Tracking: hiệu ứng augmentation {label} = W&B ({pm(e, '.')})", pm(e, ".") in track)
ret_aug = 100 * ta[lvt.index(4)][0] / ta[0][0]
check(f"README: giữ {vn(ret_aug)}% ở 4 px khi có augmentation (06: {vn(ret_r)}%)",
      f"{vn(ret_aug)}% (không tăng cường: {vn(ret_r)}%)" in readme)

print(f"\n{sum(RESULTS)}/{len(RESULTS)} mục PASS")
