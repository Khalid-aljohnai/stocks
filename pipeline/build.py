"""يجمع الأسعار والمؤشرات والتوقعات والدرجات في ملفات الواجهة out/v2.
python build.py due  ← أسماء ملفات السجل المطلوبة لتقييم التوقعات السابقة (تُقرأ من الصفحة إلى work/log)
python build.py      ← البناء
"""
import base64, datetime as dt, json, pathlib, pickle, shutil, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from indicators import *
W = pathlib.Path("work"); OUT = pathlib.Path("out/v2"); H = [1, 3, 5, 10, 20, 63]; SH = 96; KEEP = {"sa": 1250, "us": 500}; B4 = ".SR"
px = pickle.load(open(W / "px.pkl", "rb")); live = json.loads((W / "live.json").read_text()) if (W / "live.json").exists() else {"start": None, "pending": [], "agg": {}, "picks": []}
def due():
    need = set()
    for d, m, h in live["pending"]:
        D = px[m]["dates"]
        if d in D and D.index(d) + h < len(D) or d in {px[k]["dates"][-1] for k in px}: need.add(d)      # أو يوم سُجّل فيه سوق واحد وسيُضاف له الآخر
    return sorted(need)
if sys.argv[1:] == ["due"]: print("\n".join(f"v2/log/{d}.json" for d in due())); sys.exit()
meta = json.loads((W / "meta.json").read_text()); fund = json.loads((W / "fund.json").read_text()); qual = json.loads((W / "quality.json").read_text()); acc = json.loads((W / "accuracy.json").read_text()); PR = pickle.load(open(W / "preds.pkl", "rb"))
SECT = ["Technology", "Financial Services", "Healthcare", "Consumer Cyclical", "Consumer Defensive", "Industrials", "Energy", "Basic Materials", "Communication Services", "Utilities", "Real Estate"]
R = lambda x, n=2: None if x is None or not np.isfinite(x) else (round(float(x), n) if n else int(round(float(x))))
S5 = lambda x: None if x is None or not np.isfinite(x) else float(f"{float(x):.5g}")
cl = lambda x: float(min(100, max(0, x)))
import re
for q in meta:
    if q["m"] == "us" and q["k"] == "eq" and (re.search(r"-P[A-Z]*$", q["y"]) or re.search(r"\b(Fund|Term Trust|Income Trust|Municipal|Opportunities Trust|Acquisition Corp|Depositary Shares)\b", q["name"])): q["k"] = "oth"
def REF(m): return max([h for h in H if acc[m]["h"][str(h)]["proven"]], default=None)
def fscore(f, q, eq):
    if not eq: return None, []
    t = []; A = lambda k, v, good, bad: t.append((k, cl(100 * (v - bad) / (good - bad)))) if v is not None and np.isfinite(v) else None
    pe = q.get("pe"); A("pe", pe, 10, 40) if pe and pe > 0 else (t.append(("pe", 0.)) if (q.get("eps") or 0) < 0 else None)
    A("roe", f.get("roe"), .25, 0); A("de", f.get("de"), 20, 200); A("rg", f.get("rg"), .2, -.1); A("eg", f.get("eg"), .25, -.2); A("pm", f.get("pm"), .25, 0)
    if f.get("fcf") is not None and f.get("rev"): A("fcf", f["fcf"] / f["rev"], .15, -.05)
    return (R(np.mean([x[1] for x in t]), 0) if len(t) >= 3 else None), [[k, R(v, 0)] for k, v in t]
def b64(o, h, l, c, v):
    lo, hi = float(np.nanmin(l)), float(np.nanmax(h)); k = 65000 / max(hi - lo, 1e-9); q = lambda x: np.nan_to_num((x - lo) * k).round().astype("<u2"); vq = (np.log1p(np.nan_to_num(v)) * 2600).clip(0, 65535).round().astype("<u2")
    return dict(lo=lo, k=k, b=base64.b64encode(np.concatenate([q(o), q(h), q(l), q(c), vq]).tobytes()).decode())
def stock(a):
    i, m, q, f, mk, rk, pr = a; p = px[m]; A = [p[c][i].astype(float) for c in "OHLCV"]; ok = ~np.isnan(A[3]); idx = np.where(ok)[0]; o, h, l, c, v = (x[ok] for x in A); I = indicators(o, h, l, c, v); S = signals(o, h, l, c, v, I)
    g = lambda k: float(I[k].iloc[-1]); x, atr = c[-1], g("atr"); L = levels(o, h, l, c, v, atr); D = p["dates"]; n = len(c)
    sup, res = (L["s"][0][0] if L["s"] else None), (L["r"][0][0] if L["r"] else None); stale = idx[-1] < len(D) - 5; dv = float(np.nanmedian((c * v)[-20:])); adv = float(np.nanmean(v[-20:]))
    ab = lambda k: np.isfinite(g(k)) and x > g(k); roc20, r60 = (c[-1] / c[-21] - 1 if n > 21 else np.nan), (c[-1] / c[-61] - 1 if n > 61 else np.nan); v60 = float(np.std(np.diff(np.log(c[-61:])))) if n > 61 else np.nan
    trend = "up" if ab("sma50") and ab("sma200") and g("sma50") > g("sma200") else "down" if np.isfinite(g("sma200")) and not ab("sma50") and not ab("sma200") and g("sma50") < g("sma200") else "side"
    rsi, rv, mfi = g("rsi"), g("rv"), g("mfi"); sc = {}
    sc["trend"] = cl(15 * ab("sma20") + 20 * ab("sma50") + 25 * ab("sma200") + 15 * (g("ema9") > g("ema21")) + 15 * (g("macdh") > 0) + 10 * bool(S["hhhl"][-1]))
    sc["mom"] = cl(.4 * (100 - abs(rsi - 60) * 2.5) + .3 * rk["r20"] + .3 * rk["r60"]); obs = (I["obv"].iloc[-1] - I["obv"].iloc[-21]) / (20 * g("vma") + 1) if n > 21 else 0
    sc["vol"] = cl(.4 * cl(50 + 25 * (np.log(max(rv, .05))) * (1 if c[-1] >= c[-2] else -1)) + .3 * (mfi if np.isfinite(mfi) else 50) + .3 * cl(50 + 100 * obs))
    lt = [t for t in (res, *(z[0] for z in L["r"][1:]), x + 2 * atr, x + 3.5 * atr, x + 5 * atr) if t and t > x + .8 * atr]; tg = []
    for t in sorted(lt):
        if not tg or t > tg[-1] + .7 * atr: tg.append(t)
    st = max(min((sup - .5 * atr) if sup else x - 2 * atr, x - 1.2 * atr), x - 3 * atr); st = max(st, x * .5); rr = (tg[0] - x) / (x - st) if tg and x > st else None
    ds, dr = ((x / sup - 1) if sup else None), ((res / x - 1) if res else None); sc["sr"] = cl(50 + (25 if ds is not None and ds * x < 1.5 * atr else 0) - (20 if dr is not None and dr * x < .7 * atr else 0) + (20 if S["breakout"][-3:].any() else 0) - (35 if S["breakdown"][-3:].any() else 0))
    sc["risk"] = cl(100 - .7 * rk["v60"] - .3 * (100 - rk["dv"])); sc["fund"], fb = fscore(f, q, q["k"] == "eq"); sc["mkt"] = mk["score"]; sc["rr"] = cl(40 * rr) if rr else 20.
    ref = REF(m); pf, bf = (pr[ref][0], acc[m]["h"][str(ref)]["base"]) if ref else (np.nan, 0); sc["model"] = cl(50 + 400 * (pf - bf)) if np.isfinite(pf) else None   # يدخل الدرجة فقط من مدة ثبت تفوقها
    wt = dict(trend=20, mom=15, vol=10, sr=10, risk=10, fund=15, mkt=5, rr=5, model=10); u = {k: w for k, w in wt.items() if sc.get(k) is not None}; tot = sum(sc[k] * w for k, w in u.items()) / sum(u.values())
    liq = dv < (1e6 if m == "sa" else 1e6); pen = x < (1 if m == "us" else .5); hv = np.isfinite(v60) and v60 > .055; avoid = [k for k, z in (("liq", liq), ("pen", pen), ("hv", hv), ("stale", stale), ("short", n < 220)) if z]
    cls = "avoid" if avoid else "strong" if tot >= 74 and trend == "up" and rr and rr >= 1.3 and rsi < 72 and (not np.isfinite(pf) or pf >= bf - .02) else "buy" if tot >= 65 and trend != "down" and rsi < 78 and (not np.isfinite(pf) or pf >= bf - .03) else "wait" if tot >= 56 else "hold" if tot >= 45 else "reduce" if tot >= 36 else "sell"
    rl = "high" if hv or liq or sc["risk"] < 30 else "low" if sc["risk"] >= 65 else "mid"; rec = lambda k, w=3: bool(S[k][-w:].any()); C = []
    if trend == "up" and sc["trend"] >= 85 and 50 <= rsi <= 72: C.append("A")
    if trend != "up" and ab("sma20") and (rec("macd_up", 5) or rec("ema_cross_up", 5) or rec("sma50_up", 5)): C.append("B")
    if dr is not None and dr < .03 and ab("sma50") or rec("breakout"): C.append("C")
    if rec("support_bounce"): C.append("D")
    if rv > 1.8: C.append("E")
    if rsi < 32: C.append("F")
    if rk["r60"] > 85 and rk["r20"] > 70 and trend == "up": C.append("G")
    if sc["fund"] is not None and sc["fund"] >= 70: C.append("H")
    if trend == "down" and sc["trend"] <= 25: C.append("I")
    if any(rec(k) for k in ("rsi_div", "rsi_exit_low", "morning_star", "bear_engulf", "evening_star")): C.append("J")
    if bool(S["squeeze"][-1]) or (n > 40 and (c[-30:].max() / c[-30:].min() - 1) < .07): C.append("K")
    ev = "near_s" if ds is not None and ds * x < atr else "near_r" if dr is not None and dr * x < atr else ""; ev = "bk_r" if rec("breakout") else "bk_s" if rec("breakdown") else "rej" if rec("reject_res") else "bounce" if rec("support_bounce") else ev
    sg = [[k, D[idx[int(np.where(z)[0][-1])]], int(n - 1 - np.where(z)[0][-1])] for k, z in S.items() if z.any() and n - 1 - np.where(z)[0][-1] <= 30]; rs = [k for k, _, d in sg if d <= 2]
    K = KEEP[m]; w = slice(max(0, len(D) - K), None); z = ok[w]; first = int(np.argmax(z)) if z.any() else 0; full = [y[w][first:].copy() for y in A]; cc = pd.Series(full[3]).ffill().values
    for y in full[:4]: y[np.isnan(y)] = cc[np.isnan(y)]
    det = dict(f=len(D[w]) - len(cc), **b64(*full), I={k: S5(g(k)) for k in I if k not in ("obv", "ad")}, sg=sg, L=json.loads(json.dumps(L), parse_float=lambda s: S5(float(s))), P={h_: [R(t, 4) for t in pr[h_]] for h_ in H}, sc={k: R(t, 0) for k, t in sc.items()}, fb=fb, plan=dict(e=[S5(max(sup or 0, x - .6 * atr)), S5(x)], c=S5(res), st=S5(st), t=[S5(t) for t in tg[:3]], rr=R(rr)), av=avoid,
               F={k: (S5(t) if isinstance(t, float) else t) for k, t in f.items() if k != "at"} | {k: (S5(q[k]) if isinstance(q[k], float) else q[k]) for k in ("fpe", "eps", "ex", "cur", "ed", "ede") if q.get(k) is not None})
    sp = c[-30:]; a0, a1 = sp.min(), sp.max(); row = [q["id"], q["name"], q["k"], SECT.index(f["sector"]) if f.get("sector") in SECT else -1, R((q["mc"] or 0) / 1e6, 0), S5(x), R(100 * (c[-1] / c[-2] - 1)), R(v[-1], 0), R(adv, 0), R(rv), R(rsi, 1), R(100 * g("macdh") / x, 3), R(100 * (x / g("sma20") - 1), 1), R(100 * (x / g("sma50") - 1), 1), R(100 * (x / g("sma200") - 1), 1),
        ["down", "side", "up"].index(trend) - 1, S5(sup), S5(res), R(100 * atr / x), *[R(pr[h_][0], 3) for h_ in H], R(100 * pr[20][1], 1), R(100 * pr[20][3], 1), R(tot, 0), cls, rl, "".join(C), ev, rs, R(rr), S5(q.get("pe")), S5(q.get("pb")), R(q.get("dy")), R(100 * f["roe"], 1) if f.get("roe") is not None else None, R(f.get("de"), 0), R(100 * f["rg"], 1) if f.get("rg") is not None else None, R(100 * f["eg"], 1) if f.get("eg") is not None else None, R(100 * f["pm"], 1) if f.get("pm") is not None else None, sc["fund"], q.get("ed"), D[idx[-1]] if idx[-1] < len(D) - 1 else 0, R(100 * roc20, 1), R(100 * r60, 1), "".join(chr(48 + int(40 * (t - a0) / (a1 - a0 + 1e-9))) for t in sp), R(sc["mom"], 0), R(sc["trend"], 0), R(sc["vol"], 0), R(sc["risk"], 0)]
    return row, det
COLS = "id name k sec mc px ch vol av rv rsi macd d20 d50 d200 tr sup res atr p1 p3 p5 p10 p20 p63 lo hi score cls risk cat ev sig rr pe pb dy roe de rg eg pm fs ed old r20 r60 sp mom tsc vsc rsc".split()
def shard(s):
    a = 7
    for ch in s: a = (a * 31 + ord(ch)) % SH
    return a
CALL_H = 20
def track(live, rows, shards, now):
    """سجل المرشحين: كل سهم صُنّف «مرشح شراء» أو «قوي» يُسجّل بسعره وهدفه الأول ووقفه، ثم يُتابع حتى 20 جلسة.
    t = بلغ الهدف قبل الوقف، s = نزل إلى الوقف أولًا، e = انتهت المدة دون هدف، n = لا بيانات. إذا لُمس الاثنان في يوم واحد يُحسب s."""
    T = live.setdefault("calls", {"start": None, "o": [], "x": [], "agg": {}}); T["start"] = T["start"] or now; pos = {m: {} for m in px}; cache = {}; keep = []
    for q in meta: pos[q["m"]][q["id"]] = len(pos[q["m"]])
    def mkt(m, a, b):
        if (m, a, b) not in cache: C = px[m]["C"]; z = C[:, b] / C[:, a] - 1; cache[m, a, b] = float(np.nanmean(np.clip(z, -.9, 3)))
        return cache[m, a, b]
    for z in T["o"]:
        m = z["m"]; p = px[m]; D = p["dates"]; i = pos[m].get(z["id"])
        if z["d"] not in D: keep.append(z); continue
        j0 = D.index(z["d"]); end = min(j0 + CALL_H, len(D) - 1); st = None; c0 = float(p["C"][i, j0]) if i is not None else np.nan; hi, last = 0., None
        if np.isfinite(c0):
            for j in range(j0 + 1, end + 1):
                o, h, l, c = (float(p[k][i, j]) / c0 - 1 for k in "OHLC")
                if not np.isfinite(c): continue
                hi = max(hi, h); last = (j, c)
                if o >= z["tp"]: st, r = "t", o
                elif l <= z["sp"]: st, r = "s", min(o, z["sp"])
                elif h >= z["tp"]: st, r = "t", z["tp"]
                if st: break
        if not st and end - j0 >= CALL_H: st, r = ("e", last[1]) if last else ("n", None)
        if last: z.update(n=last[0] - j0, r=R(r if st else last[1], 4), hi=R(hi, 4), mr=R(mkt(m, j0, last[0]), 4), e=D[last[0]])
        if not st: keep.append(z); continue
        z["st"] = st; T["x"].append(z)
        if st != "n":
            g = T["agg"].setdefault(f"{m}|{z['k']}", dict(n=0, t=0, s=0, e=0, r=0., mr=0.)); g["n"] += 1; g[st] += 1; g["r"] += z["r"]; g["mr"] += z["mr"]
    T["o"] = keep; T["x"] = T["x"][-4000:]; have = {(z["m"], z["id"]) for z in keep}; ci = {k: i for i, k in enumerate(COLS)}
    for m in rows:
        for x in rows[m]:
            if x[ci["cls"]] not in ("strong", "buy") or x[ci["k"]] != "eq" or x[ci["old"]] or (m, x[0]) in have: continue
            pl = shards[shard(x[0])][x[0]]["plan"]; c = pl["e"][1]
            if not pl["t"] or not pl["st"] or not c: continue
            T["o"].append(dict(id=x[0], m=m, k=x[ci["cls"]], d=px[m]["dates"][-1], c=c, tp=R(pl["t"][0] / c - 1, 4), sp=R(pl["st"] / c - 1, 4), sc=x[ci["score"]]))
def main():
    if OUT.exists(): shutil.rmtree(OUT)
    (OUT / "log").mkdir(parents=True); now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"); rows, shards, mks, snap = {}, {}, {}, {}
    for m in ("sa", "us"):
        p = px[m]; n = len(p["ids"]); C = pd.DataFrame(p["C"].T).ffill(limit=5); r = C.pct_change(); last = C.iloc[-1]; prc = lambda s: (s.rank(pct=True) * 100).fillna(50).values
        rk = dict(r20=prc(last / C.iloc[-21] - 1), r60=prc(last / C.iloc[-61] - 1), v60=prc(r.iloc[-60:].std()), dv=prc((C * pd.DataFrame(p["V"].T)).iloc[-20:].median()))
        s50, s200 = C.rolling(50).mean(), C.rolling(200).mean(); b50, b200 = float((last > s50.iloc[-1]).mean()), float((last > s200.iloc[-1]).mean()); mk = {"score": cl(50 * b50 + 50 * b200), "b50": R(b50, 3), "b200": R(b200, 3), "d": p["dates"][-1], "n": n}
        Q = [q for q in meta if q["m"] == m]; assert [q["y"] for q in Q] == p["ids"]
        pr = [{h: tuple(float(PR[m][h][k][i]) for k in ("p", "lo", "mid", "hi")) for h in H} for i in range(n)]
        with Pool(2) as po: res = po.map(stock, [(i, m, Q[i], fund.get(p["ids"][i], {}), mk, {k: float(v[i]) for k, v in rk.items()}, pr[i]) for i in range(n)], chunksize=30)
        rows[m] = [x[0] for x in res]
        for x, d in res: shards.setdefault(shard(x[0]), {})[x[0]] = d
        ew = (1 + r.clip(-.3, .3).mean(axis=1).fillna(0)).cumprod(); mk["ew"] = [R(100 * float(x) / float(ew.iloc[-250]), 2) for x in ew.iloc[-250:]]; mk["ewd"] = p["dates"][-250:]
        mk["ix"] = {s: {"name": z["name"], "d": z["d"][-250:], "c": z["c"][-250:]} for s, z in p["ix"].items()}; mk["cal"] = p["dates"][-KEEP[m]:]; mks[m] = mk
        d = p["dates"][-1]; snap[m] = {"d": d, "ids": [q["id"] for q in Q], "c": [S5(float(x)) if np.isfinite(x) else None for x in p["C"][:, -1]], "p": {h: [R(x[h][0] * 1000, 0) if np.isfinite(x[h][0]) else None for x in pr] for h in H}}
    # تاسي: المزود يعطي آخر إغلاق فقط، فنبني التاريخ يومًا بيوم
    t = mks["sa"]["ix"].get("^TASI.SR"); hist = dict(live.get("tasi", [])); hist.update(zip(t["d"], t["c"]) if t else []); live["tasi"] = sorted(hist.items()); 
    if t: t["d"], t["c"] = [x[0] for x in live["tasi"]], [x[1] for x in live["tasi"]]
    # تقييم التوقعات السابقة
    had = {d for d, _, _ in live["pending"]}
    keep = []
    for d, m, h in live["pending"]:
        D = px[m]["dates"]
        if d not in D: continue
        i = D.index(d) + h; f = W / "log" / f"{d}.json"
        if i >= len(D): keep.append([d, m, h]); continue
        if not f.exists(): raise SystemExit(f"ناقص: {f}. شغّل build.py due واقرأ الملفات المطلوبة.")
        s = json.loads(f.read_text())[m]; pos = {q["id"]: k for k, q in enumerate(x for x in meta if x["m"] == m)}; b = acc[m]["h"][str(h)]["base"]; P_, Y_, X_ = [], [], []
        j0 = D.index(d)
        for k, q in enumerate(s["ids"]):
            a = pos.get(q); y = s["p"][str(h)][k]
            if a is None or y is None: continue
            c0, c1 = px[m]["C"][a, j0], px[m]["C"][a, i]
            if np.isfinite(c0) and np.isfinite(c1): P_.append(y / 1000); Y_.append(c1 / c0 - 1); X_.append(q)
        P_, Y_ = np.array(P_), np.array(Y_)
        if len(P_) < 50: continue
        g = live["agg"].setdefault(f"{m}|{h}", dict(days=0, n=0, hit=0, br=0., b0=0., ab=0., tp=0, fp=0, fn=0, top=0., all=0.)); up = Y_ > 0; pd_ = P_ >= .5; o = np.argsort(-P_)[:20]
        g["days"] += 1; g["n"] += len(P_); g["hit"] += int((up == pd_).sum()); g["br"] += float(((P_ - up) ** 2).sum()); g["b0"] += float(((b - up) ** 2).sum()); g["ab"] += int((up == (b >= .5)).sum()); g["tp"] += int((up & pd_).sum()); g["fp"] += int((~up & pd_).sum()); g["fn"] += int((up & ~pd_).sum()); g["top"] += float(Y_[o].mean()); g["all"] += float(Y_.mean())
        for z in live["picks"]:
            if z["d"] == d and z["m"] == m and z["h"] == h and z["id"] in X_: z["r"], z["e"], z["mr"] = R(float(Y_[X_.index(z["id"])]), 4), D[i], R(float(Y_.mean()), 4)
    live["pending"] = keep; seen = {(d, m, h) for d, m, h in keep} | {(z["d"], z["m"], z["h"]) for z in live["picks"]}; names = [*("sa", "us")]
    for m in names:
        d = snap[m]["d"]
        for h in H:
            if (d, m, h) in seen: continue
            live["pending"].append([d, m, h]); pp = [(x if x is not None else -1, k) for k, x in enumerate(snap[m]["p"][h])]
            for x, k in sorted(pp, reverse=True)[:10]: live["picks"].append(dict(id=snap[m]["ids"][k], m=m, h=h, d=d, p=x / 1000, c=snap[m]["c"][k], at=now))
    track(live, rows, shards, now)
    live["picks"] = live["picks"][-6000:]; live["start"] = live["start"] or now
    for d in {snap[m]["d"] for m in names}: 
        o = W / "log" / f"{d}.json"
        if not o.exists() and d in had: raise SystemExit(f"ناقص: {o}. اقرأه قبل البناء حتى لا يُفقد سجل اليوم.")
        s = json.loads(o.read_text()) if o.exists() else {}; s.update({m: snap[m] for m in names if snap[m]["d"] == d and m not in s}); (OUT / "log" / f"{d}.json").write_text(json.dumps(s, separators=(",", ":")))
    J = lambda f, o: (OUT / f).write_text(json.dumps(o, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    J("index.json", {"at": now, "cols": COLS, "sect": SECT, "rows": rows, "sh": SH}); J("market.json", {"at": now, "mk": mks, "q": qual}); J("accuracy.json", acc); J("live.json", live)
    nw = W / "news.json"; J("news.json", json.loads(nw.read_text()) if nw.exists() else {})
    for k, v in shards.items(): J(f"d-{k}.json", v)
    print({m: len(rows[m]) for m in rows}, "MB", round(sum(f.stat().st_size for f in OUT.rglob("*.json")) / 1e6, 1))
if __name__ == "__main__": main()
