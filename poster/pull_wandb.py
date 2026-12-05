"""Chụp số liệu E2 (16 run chính) và E9 từ W&B API công khai ra CSV, để hình poster đọc từ CSV.

python -I pull_wandb.py
"""
import csv
import json
import os
import re
import sys
import urllib.request

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ENTITY = "24122039kiki-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm"
PROJECT = "randumb-reproduction-24TNT"
URL = f"https://wandb.ai/{ENTITY}/{PROJECT}/runs/"
Q = """query($cursor:String,$filters:JSONString){project(name:"%s",entityName:"%s"){
runs(first:100,after:$cursor,filters:$filters){pageInfo{hasNextPage endCursor}
edges{node{name displayName state createdAt summaryMetrics}}}}}""" % (PROJECT, ENTITY)


def runs_of(group):
    """Trả về mọi run của một nhóm W&B."""
    out, cursor = [], None
    while True:
        body = json.dumps({"query": Q, "variables": {"cursor": cursor, "filters": json.dumps({"group": group})}}).encode()
        req = urllib.request.Request("https://api.wandb.ai/graphql", body,
                                     {"Content-Type": "application/json", "User-Agent": "randumb-team-script"})
        page = json.load(urllib.request.urlopen(req, timeout=60))["data"]["project"]["runs"]
        for e in page["edges"]:
            n = e["node"]
            n["summaryMetrics"] = json.loads(n["summaryMetrics"] or "{}")
            out.append(n)
        if not page["pageInfo"]["hasNextPage"]:
            return out
        cursor = page["pageInfo"]["endCursor"]


# E2: chỉ lấy 16 run chính, tên đúng dạng E2-<dataset>-<backbone>-<method>-seed0.
# Mỗi tên có hai run (chạy lại cùng ngày 16/11) cho cùng final_accuracy; kiểm tra điều đó rồi
# chọn run chạy trước, là run Docs/report4.md và deck đã dẫn.
pat = re.compile(r"^E2-(cifar100|cub|imagenet-r|imagenet-a)-(in1k|in21k)-(randumb|ncm)-seed0$")
by_name = {}
for r in runs_of("E2"):
    if pat.match(r["displayName"]) and r["state"] == "finished":
        by_name.setdefault(r["displayName"], []).append(r)
assert len(by_name) == 16, f"cần 16 tên run E2 chính, có {len(by_name)}"
rows = []
for name, group in by_name.items():
    accs = {round(g["summaryMetrics"]["final_accuracy"], 6) for g in group}
    assert len(accs) == 1, f"{name}: các run trùng tên cho số khác nhau {accs}"
    r = min(group, key=lambda g: g["createdAt"])
    m = pat.match(name)
    s = r["summaryMetrics"]
    rows.append(dict(run_id=r["name"], name=name, dataset=m[1], backbone=m[2], method=m[3],
                     final_accuracy=s["final_accuracy"], paper_accuracy=s["paper_accuracy"],
                     n_duplicates=len(group), wandb_url=URL + r["name"]))
rows.sort(key=lambda r: (r["dataset"], r["backbone"], r["method"]))
with open(os.path.join(HERE, "data", "e2_main.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

e9 = [r for r in runs_of("E9") if r["state"] == "finished"]
assert len(e9) == 1
s = e9[0]["summaryMetrics"]
with open(os.path.join(HERE, "data", "e9.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["run_id", "name", "agreement_pct", "cosine_sim_W", "max_diff_S_oas", "wandb_url"])
    w.writerow([e9[0]["name"], e9[0]["displayName"], s["agreement_pct"], s["cosine_sim_W"], s["max_diff_S_oas"], URL + e9[0]["name"]])
print("e2_main.csv:", len(rows), "run; e9.csv: 1 run")
