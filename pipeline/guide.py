"""المرشد: قواعد دخول وخروج ثابتة للسوقين، ومحفظة وهمية لكل سوق تطبقها وحدها. يكتب out/v2/guide.json.
القرار عند الإغلاق والتنفيذ بافتتاح الجلسة التالية. لا تُغيَّر القواعد بعد رؤية النتائج دون بدء سجل جديد.
دخول: السوق أخضر (نصف الأسهم فوق متوسط 50 يومًا) + السهم ضمن أقوى 20 (زخم 12 شهرًا دون الأخير، والقرب من قمة سنة) + إغلاقه فوق متوسط 50 يومًا.
النطاق: السعودي أعلى 60% سيولة. الأمريكي أكبر 300 سهم تداولًا بسعر فوق 5 دولارات.
خروج: إغلاق تحت الوقف المتحرك (أعلى إغلاق منذ الشراء ناقص 3 ATR) أو خروج السهم من أقوى 40%.
"""
import json, pathlib, pickle, re
import numpy as np, pandas as pd
W = pathlib.Path("work"); OUT = pathlib.Path("out/v2"); N, TOP, K, KEEP, GATE, RISK, VER = 10, 20, 3., .6, .5, .01, 1
MK = {"sa": dict(cost=.0025, cap=100000., top=None, floor=1, ix=None), "us": dict(cost=.0015, cap=25000., top=300, floor=5, ix="^GSPC")}
OTH = re.compile(r"-P[A-Z]*$"); FUND = re.compile(r"\b(Fund|Term Trust|Income Trust|Municipal|Opportunities Trust|Acquisition Corp|Depositary Shares)\b")
def prep(p, eq, top=None, floor=1, cost=.0025):
    O, H, L, C, V = (pd.DataFrame(p[c][eq].T.astype(float)) for c in "OHLCV"); F = C.ffill(limit=5); pc = C.shift()
    atr = np.maximum(H - L, np.maximum((H - pc).abs(), (L - pc).abs())).ewm(alpha=1 / 14, min_periods=14).mean()
    dv = (F * V).rolling(60, min_periods=40).median(); liq = ((dv.rank(axis=1, ascending=False) <= top) if top else (dv.rank(axis=1, pct=True) > .4)) & (F > floor); z = lambda x: x.where(liq).rank(axis=1, pct=True)
    sc = (z(F.shift(21) / F.shift(252) - 1) + z(F / F.rolling(252).max())) / 2; s50 = F.rolling(50).mean()
    ew = (1 + F.pct_change(fill_method=None).clip(-.3, .3).where(liq.shift(1, fill_value=False)).mean(axis=1).fillna(0)).cumprod()
    return dict(O=O.values, C=C.values, F=F.values, A=atr.values, rk=sc.rank(axis=1, ascending=False).values, pr=sc.rank(axis=1, pct=True).values, s50=s50.values, cost=cost, b=(((F > s50) & liq).sum(axis=1) / liq.sum(axis=1).clip(lower=1) if top else (F > s50).sum(axis=1) / F.notna().sum(axis=1)).values, ew=ew.values)
def picks(P, y, held):
    r = np.where(np.isfinite(P["rk"][y]), P["rk"][y], 1e9)
    return [int(i) for i in np.argsort(r, kind="stable")[:TOP] if r[i] < 1e9 and i not in held and P["C"][y, i] > P["s50"][y, i] and P["A"][y, i] > 0]
def step(P, S, t):
    """جلسة واحدة: نفّذ قرارات أمس على افتتاح اليوم، ثم حدّث الوقف وقرارات الغد. S = {cash,pos:{i:{q,x,st,hi,ex,t0,s0}},done:[]}"""
    y = t - 1; pos = S["pos"]; E = S["cash"] + sum(z["q"] * P["F"][y, i] for i, z in pos.items())
    for i in [i for i, z in pos.items() if z["ex"] and np.isfinite(P["O"][t, i])]:
        z = pos.pop(i); o = P["O"][t, i] * (1 - P["cost"]); S["cash"] += z["q"] * o; S["done"].append(dict(i=i, a=z["t0"], b=t, x=z["x"], o=o, q=z["q"], r=o / z["x"] - 1, why=z["ex"]))
    if P["b"][y] >= GATE:
        c = [i for i in picks(P, y, pos) if np.isfinite(P["O"][t, i])]
        for i in c[:max(0, N - len(pos))]:
            o = P["O"][t, i]; w = min(1 / N, RISK / (K * P["A"][y, i] / o)) * E; w = min(w, S["cash"])
            if w < .02 * E: continue
            S["cash"] -= w; pos[i] = dict(q=w / (o * (1 + P["cost"])), x=o * (1 + P["cost"]), st=o - K * P["A"][y, i], s0=o - K * P["A"][y, i], hi=o, ex="", t0=t)
    for i, z in pos.items():
        c = P["C"][t, i]
        if not np.isfinite(c): continue
        z["hi"] = max(z["hi"], c); z["st"] = max(z["st"], z["hi"] - K * P["A"][t, i])
        if not z["ex"]: z["ex"] = "stop" if c < z["st"] else "rank" if not P["pr"][t, i] >= KEEP else ""
    return S["cash"] + sum(z["q"] * P["F"][t, i] for i, z in pos.items())
def history(P, D, ix=None):
    a = 255; S = dict(cash=1., pos={}, done=[]); eq = [step(P, S, t) for t in range(a, len(D))]; mk = P["ew"][a:] / P["ew"][a - 1]; e = np.array(eq); d = D[a:]; Y = {}
    for i, x in enumerate(d): Y.setdefault(x[:4], [i, i])[1] = i
    g = lambda v, i, j: float(v[j] / (v[i - 1] if i else 1.) - 1); dd = lambda v: float((1 - v / np.maximum.accumulate(np.r_[1., v])[1:]).max()); r = np.array([z["r"] for z in S["done"]]); s = list(range(0, len(d), 5)); s = s if s[-1] == len(d) - 1 else s + [len(d) - 1]
    x = pd.Series(ix["c"], ix["d"]).reindex(D).ffill().values if ix else None
    return dict(iret=round(float(x[-1] / x[a - 1] - 1), 4) if ix is not None else None, frm=d[0], to=d[-1], y=[[k, round(g(e, i, j), 4), round(g(mk, i, j), 4)] for k, (i, j) in Y.items()], ret=round(e[-1] - 1, 4), mret=round(mk[-1] - 1, 4), dd=round(dd(e), 4), mdd=round(dd(mk), 4), n=len(r), win=round(float((r > 0).mean()), 3), aw=round(float(r[r > 0].mean()), 4), al=round(float(r[r <= 0].mean()), 4),
                days=round(float(np.mean([z["b"] - z["a"] for z in S["done"]])), 0), t=[d[i] for i in s], e=[round(float(e[i]), 4) for i in s], m=[round(float(mk[i]), 4) for i in s])
def market(m, p, meta, old):
    c0 = MK[m]; CAP = c0["cap"]; meta = [q for q in meta if q["m"] == m]; D = p["dates"]; eq = [i for i, q in enumerate(meta) if q["k"] == "eq" and not (m == "us" and (OTH.search(q["y"]) or FUND.search(q["name"])))]; ids = [meta[i]["id"] for i in eq]; at = {s: i for i, s in enumerate(ids)}
    P = prep(p, eq, c0["top"], c0["floor"], c0["cost"]); T = len(D) - 1
    if old and old["ver"] != VER: raise SystemExit("إصدار قواعد المرشد تغير. احفظ السجل القديم قبل بدء سجل جديد.")
    S = old or dict(ver=VER, start=D[T], last=D[T], cash=CAP, pos=[], done=[], eq=[[D[T], CAP, float(P["ew"][T])]])
    if S["last"] not in D: raise SystemExit("آخر يوم في محفظة المرشد غير موجود في الأسعار.")
    j = D.index(S["last"]); X = dict(cash=S["cash"], pos={}, done=[]); lost = [z for z in S["pos"] if z["id"] not in at]; base = S["eq"][0]
    for z in S["pos"]:
        if z["id"] not in at: continue
        i = at[z["id"]]; k = P["F"][j, i] / z["c"] if z["c"] and np.isfinite(P["F"][j, i]) else 1.   # توزيع أو تجزئة غيّرت الأسعار السابقة
        X["pos"][i] = dict(q=z["q"] / k, x=z["x"] * k, st=z["st"] * k, s0=z["s0"] * k, hi=z["hi"] * k, ex=z["ex"], t0=z["d"])
    keep = sum(z["q"] * z["c"] for z in lost)
    for t in range(j + 1, T + 1):
        e = step(P, X, t) + keep; b0 = D.index(base[0]) if base[0] in D else None; S["eq"].append([D[t], round(e, 2), float(P["ew"][t] / P["ew"][b0] * base[2]) if b0 is not None else S["eq"][-1][2] * float(P["ew"][t] / P["ew"][t - 1])])
        for z in X["pos"].values():
            if z["t0"] == t: z["t0"] = D[t]
        for z in X["done"]:
            if z["b"] == t: z["b"] = D[t]
    S["done"] += [dict(id=ids[z["i"]], a=z["a"], b=z["b"], x=round(z["x"], 4), o=round(z["o"], 4), q=round(z["q"], 4), r=round(z["r"], 4), why=z["why"]) for z in X["done"]]
    S["cash"], S["last"] = X["cash"], D[T]; S["pos"] = [dict(id=ids[i], d=z["t0"], q=z["q"], x=z["x"], st=z["st"], s0=z["s0"], hi=z["hi"], ex=z["ex"], c=float(P["F"][T, i])) for i, z in X["pos"].items()] + lost
    g = bool(P["b"][T] >= GATE); held = {at[z["id"]] for z in S["pos"] if z["id"] in at}; stay = sum(not z["ex"] for z in S["pos"]); E = S["eq"][-1][1]; plan = []; L = {}
    if g:
        for i in picks(P, T, held)[:max(0, N - stay)]: c = P["C"][T, i]; plan.append(dict(id=ids[i], st=round(float(c - K * P["A"][T, i]), 4), w=round(min(1 / N, RISK / (K * P["A"][T, i] / c)), 4)))
    for i, s in enumerate(ids):
        r, c, a = P["rk"][T, i], P["C"][T, i], P["A"][T, i]
        if not (np.isfinite(r) and np.isfinite(c) and np.isfinite(a)): continue
        ok, up = r <= TOP, bool(c > P["s50"][T, i]); L[s] = [int(r), round(float(P["pr"][T, i]) * 100), round(float(a), 4), int(up), "in" if ok and up and g else "wait" if ok and up else "weak" if P["pr"][T, i] < KEEP else "mid"]
    o = dict(d=D[T], gate=dict(on=g, b=round(float(P["b"][T]), 3), need=GATE, h=[round(float(x), 3) for x in P["b"][-60:]]), rule=dict(N=N, top=TOP, k=K, keep=KEEP * 100, risk=RISK, cost=c0["cost"], cap=CAP, uni=c0["top"]), n=len(L), list=L, plan=plan, paper=S, hist=history(P, D, p["ix"].get(c0["ix"])))
    print("guide", m, o["d"], "gate", g, o["gate"]["b"], "listed", len(L), "states", {k: sum(x[4] == k for x in L.values()) for k in ("in", "wait", "mid", "weak")}, "open", len(S["pos"]), "closed", len(S["done"])); return o
def main():
    px = pickle.load(open(W / "px.pkl", "rb")); meta = json.loads((W / "meta.json").read_text()); f = W / "guide.json"; old = json.loads(f.read_text()) if f.exists() else {}
    if "paper" in old: old = {"sa": old}   # الصيغة الأولى كانت للسوق السعودي وحده
    o = {m: market(m, px[m], meta, old.get(m, {}).get("paper")) for m in MK}; OUT.mkdir(parents=True, exist_ok=True); (OUT / "guide.json").write_text(json.dumps(o, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
if __name__ == "__main__": main()
