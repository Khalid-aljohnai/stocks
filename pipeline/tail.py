"""Yahoo يُسقط أحيانًا، وخصوصًا فجرًا، آخر يوم منشور لسوق ثم يعيده. نحفظ آخر 6 أيام كما جُلبت من قبل ونعيد الناقص منها.
لا يُخترع أي سعر: كل قيمة هنا جُلبت فعلًا في تشغيل سابق، وتُضبط فقط بنسبة إغلاق يوم مشترك (توزيعات أو تجزئة).
"""
import json, pathlib, pickle, sys
import numpy as np
W = pathlib.Path("work"); N = 6
def dump(px):
    o = {}
    for m, p in px.items():
        a = {c: [[None if np.isnan(v) else float(v) for v in r] for r in p[c][:, -N:]] for c in "OHLCV"}
        o[m] = {"dates": p["dates"][-N:], "ids": p["ids"], **a, "ix": {s: {**x, "d": x["d"][-N:], "c": x["c"][-N:]} for s, x in p["ix"].items()}}
    return json.dumps(o, ensure_ascii=False, separators=(",", ":")).encode()
def restore(tail, want):
    """يعيد الأيام الناقصة حتى want[m] فقط. يرجع ما أُضيف لكل سوق."""
    px = pickle.load(open(W / "px.pkl", "rb")); q = json.loads((W / "quality.json").read_text()); meta = json.loads((W / "meta.json").read_text()); done = {}
    for m, p in px.items():
        t = tail.get(m); last = p["dates"][-1]
        if not t or m not in want or last >= want[m]: continue
        new = [d for d in t["dates"] if last < d <= want[m]]
        if want[m] not in new or last not in t["dates"]: continue   # لا يوم مشترك للضبط: يبقى التوقف كما هو
        ti = {s: i for i, s in enumerate(t["ids"])}; T = {c: np.array(t[c], dtype=float) for c in "OHLCV"}; k0 = t["dates"].index(last); K = [t["dates"].index(d) for d in new]
        add = {c: np.full((len(p["ids"]), len(new)), np.nan, np.float32) for c in "OHLCV"}
        for i, s in enumerate(p["ids"]):
            j = ti.get(s)
            if j is None: continue
            a, b = p["C"][i, -1], T["C"][j, k0]; f = a / b if a > 0 and b > 0 else 1.0
            if not .2 < f < 5: continue
            for c in "OHLC": add[c][i] = T[c][j, K] * f
            add["V"][i] = T["V"][j, K]
        have = int((~np.isnan(add["C"][:, -1])).sum())
        if have < len(p["ids"]) * .7: continue
        for c in "OHLCV": p[c] = np.concatenate([p[c], add[c]], axis=1)
        p["dates"] = p["dates"] + new
        for s, x in t["ix"].items():
            y = p["ix"].setdefault(s, {"name": x["name"], "d": [], "c": []})
            for d, c in zip(x["d"], x["c"]):
                if d <= want[m] and (not y["d"] or d > y["d"][-1]): y["d"].append(d); y["c"].append(c)
        pos = {s: i for i, s in enumerate(p["ids"])}
        for r in meta:
            if r["m"] == m: r["last"] = p["dates"][int(np.where(~np.isnan(p["C"][pos[r["y"]]]))[0][-1])]
        q["m"][m]["last"] = want[m]; q["m"][m]["days"] = len(p["dates"]); done[m] = new
        q["log"].append({"t": q["at"], "level": "info", "msg": f"{m}: أُعيد يوم {'، '.join(new)} من آخر جلب لأن المصدر أسقطه مؤقتًا"})
    if done:
        pickle.dump(px, open(W / "px.pkl", "wb")); (W / "quality.json").write_text(json.dumps(q, ensure_ascii=False)); (W / "meta.json").write_text(json.dumps(meta, ensure_ascii=False))
    return done
