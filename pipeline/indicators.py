"""المؤشرات الفنية والأنماط والإشارات. كل قيمة عند اليوم t تستخدم بيانات حتى إغلاق t فقط."""
import numpy as np, pandas as pd
def wilder(x, n): return x.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
def ema(x, n): return x.ewm(span=n, adjust=False, min_periods=n).mean()
def indicators(o, h, l, c, v):
    O, H, L, C, V = (pd.Series(np.asarray(x, float)) for x in (o, h, l, c, v)); I = {}
    for n in (20, 50, 100, 200): I[f"sma{n}"] = C.rolling(n).mean()
    for n in (9, 21, 50): I[f"ema{n}"] = ema(C, n)
    d = C.diff(); up, dn = wilder(d.clip(lower=0), 14), wilder(-d.clip(upper=0), 14)
    I["rsi"] = (100 * up / (up + dn).replace(0, np.nan)).fillna(50).where(up.notna())
    I["macd"] = ema(C, 12) - ema(C, 26); I["macds"] = I["macd"].ewm(span=9, adjust=False, min_periods=9).mean(); I["macdh"] = I["macd"] - I["macds"]
    r = I["rsi"]; lo, hi = r.rolling(14).min(), r.rolling(14).max(); I["srsi"] = (100 * (r - lo) / (hi - lo).replace(0, np.nan)).rolling(3).mean()
    I["roc"] = 100 * (C / C.shift(10) - 1)
    tp = (H + L + C) / 3; ma = tp.rolling(20).mean()
    w = np.lib.stride_tricks.sliding_window_view(tp.values, 20) if len(tp) >= 20 else np.empty((0, 20))
    md = np.full(len(tp), np.nan); md[19:] = np.abs(w - w.mean(1, keepdims=True)).mean(1) if len(w) else np.nan
    I["cci"] = (tp - ma) / (0.015 * pd.Series(md).replace(0, np.nan))
    sd = C.rolling(20).std(ddof=0); I["bbu"], I["bbl"] = I["sma20"] + 2 * sd, I["sma20"] - 2 * sd
    I["bbw"] = (I["bbu"] - I["bbl"]) / I["sma20"]; I["pb"] = (C - I["bbl"]) / (I["bbu"] - I["bbl"]).replace(0, np.nan)
    tr = pd.concat([H - L, (H - C.shift()).abs(), (L - C.shift()).abs()], axis=1).max(axis=1); I["atr"] = wilder(tr, 14)
    e20 = ema(C, 20); I["kcu"], I["kcl"] = e20 + 1.5 * I["atr"], e20 - 1.5 * I["atr"]
    I["obv"] = (np.sign(d.fillna(0)) * V.fillna(0)).cumsum(); I["vma"] = V.rolling(20).mean(); I["rv"] = V / V.shift().rolling(20).mean().replace(0, np.nan)
    mf = tp * V; pos, neg = mf.where(tp.diff() > 0, 0).rolling(14).sum(), mf.where(tp.diff() < 0, 0).rolling(14).sum(); I["mfi"] = 100 * pos / (pos + neg).replace(0, np.nan)
    I["ad"] = (((C - L) - (H - C)) / (H - L).replace(0, np.nan) * V).fillna(0).cumsum()
    I["hi55"], I["lo55"] = H.shift().rolling(55).max(), L.shift().rolling(55).min()
    return I
def signals(o, h, l, c, v, I):
    O, H, L, C, V = (pd.Series(np.asarray(x, float)) for x in (o, h, l, c, v)); S = {}
    b, rg = (C - O).abs(), (H - L); pu, pd_ = H - np.maximum(O, C), np.minimum(O, C) - L; g, rd = C > O, C < O
    ab = b.rolling(10).mean(); dn, up = C < C.shift(5), C > C.shift(5); X = lambda a, b_: (a > b_) & (a.shift() <= b_.shift())
    S["hammer"] = (pd_ > 2 * b) & (pu < .3 * rg) & (b > .05 * rg) & (rg > 0) & dn; S["inv_hammer"] = (pu > 2 * b) & (pd_ < .3 * rg) & (b > .05 * rg) & (rg > 0) & dn
    S["shooting_star"] = (pu > 2 * b) & (pd_ < .3 * rg) & (b > .05 * rg) & (rg > 0) & up; S["doji"] = (b <= .05 * rg) & (rg > 0)
    S["bull_engulf"] = g & rd.shift(fill_value=False) & (C >= O.shift()) & (O <= C.shift()) & (b > b.shift()); S["bear_engulf"] = rd & g.shift(fill_value=False) & (O >= C.shift()) & (C <= O.shift()) & (b > b.shift())
    big2, small1 = b.shift(2) > ab.shift(2), b.shift() < .5 * ab.shift(); mid2 = (O.shift(2) + C.shift(2)) / 2
    S["morning_star"] = rd.shift(2, fill_value=False) & big2 & small1 & g & (C > mid2); S["evening_star"] = g.shift(2, fill_value=False) & big2 & small1 & rd & (C < mid2)
    q = b > .7 * ab; three = lambda s: s & s.shift(fill_value=False) & s.shift(2, fill_value=False) & q & q.shift(fill_value=False) & q.shift(2, fill_value=False)
    S["three_soldiers"] = three(g) & (C > C.shift()) & (C.shift() > C.shift(2)); S["three_crows"] = three(rd) & (C < C.shift()) & (C.shift() < C.shift(2))
    S["ema_cross_up"], S["ema_cross_dn"] = X(I["ema9"], I["ema21"]), X(I["ema21"], I["ema9"]); S["golden"], S["death"] = X(I["sma50"], I["sma200"]), X(I["sma200"], I["sma50"])
    S["macd_up"], S["macd_dn"] = X(I["macd"], I["macds"]), X(I["macds"], I["macd"]); k = pd.Series(30., C.index); S["oversold"], S["overbought"] = I["rsi"] < 30, I["rsi"] > 70
    S["rsi_exit_low"] = X(I["rsi"], k); S["sma50_up"] = X(C, I["sma50"])
    lo20, pl, pr = C.rolling(5).min(), C.shift(8).rolling(30).min(), I["rsi"].shift(8).rolling(30).min(); S["rsi_div"] = (C <= lo20) & (C < pl) & (I["rsi"] > pr + 3) & (I["rsi"] < 45)
    S["vol_spike"] = I["rv"] > 2; bo = X(C, I["hi55"]) | ((C > I["hi55"]) & (C.shift() <= I["hi55"].shift())); S["breakout"] = bo; S["breakout_vol"] = bo & (I["rv"] > 1.5)
    S["breakdown"] = (C < I["lo55"]) & (C.shift() >= I["lo55"].shift())
    lev = I["hi55"].where(bo).ffill(limit=5); S["failed_breakout"] = (C < lev) & (C.shift() >= lev.shift()) & ~bo
    S["reject_res"] = (H >= I["hi55"] * .995) & (C < I["hi55"] * .985) & rd; S["support_bounce"] = (L <= I["lo55"] + I["atr"]) & (C > I["lo55"]) & g & (C > C.shift()) & ((C - L) > .6 * rg)
    sq = (I["bbu"] < I["kcu"]) & (I["bbl"] > I["kcl"]); S["squeeze"] = sq; S["squeeze_up"] = sq.shift(fill_value=False) & ~sq & (C > I["sma20"])
    S["hhhl"] = (H.rolling(20).max() > H.shift(20).rolling(20).max()) & (L.rolling(20).min() > L.shift(20).rolling(20).min()); S["vol_contract"] = rg.rolling(5).mean() < .6 * rg.rolling(60).mean()
    S["gap_up"], S["gap_dn"] = O > H.shift() * 1.01, O < L.shift() * .99
    S["accum"] = ((I["ad"] - I["ad"].shift(20)) > 4 * I["vma"]) & ((C / C.shift(20) - 1).abs() < .04); S["pv_div"] = (C >= C.rolling(20).max()) & (I["obv"] < I["obv"].rolling(20).max() - 2 * I["vma"])
    return {k: v_.fillna(False).values.astype(bool) for k, v_ in S.items()}
FEATS = "r1 r3 r5 r10 r20 r60 r120 r250 v20 v60 atrp rsi macdh pb bbw d20 d50 d200 rv lto mfi dh dl srsi cci obvs".split()
def features(c, v, I):
    C, V = pd.Series(np.asarray(c, float)), pd.Series(np.asarray(v, float)); lr = np.log(C).diff(); F = {}
    for n in (1, 3, 5, 10, 20, 60, 120, 250): F[f"r{n}"] = np.log(C / C.shift(n))
    F["v20"], F["v60"], F["atrp"], F["rsi"] = lr.rolling(20).std(), lr.rolling(60).std(), I["atr"] / C, I["rsi"]; F["macdh"] = I["macdh"] / I["atr"].replace(0, np.nan); F["pb"], F["bbw"] = I["pb"], I["bbw"]
    for n in (20, 50, 200): F[f"d{n}"] = C / I[f"sma{n}"] - 1
    F["rv"] = np.log(I["rv"].clip(lower=.01)); F["lto"] = np.log((C * V).rolling(20).mean().clip(lower=1)); F["mfi"] = I["mfi"]; F["dh"], F["dl"] = C / I["hi55"] - 1, C / I["lo55"] - 1
    F["srsi"], F["cci"] = I["srsi"], I["cci"]; F["obvs"] = (I["obv"] - I["obv"].shift(20)) / (20 * I["vma"]).replace(0, np.nan)
    return np.column_stack([F[k].values for k in FEATS]).astype(np.float32)
def levels(o, h, l, c, v, atr):
    """دعم/مقاومة: قمم وقيعان مؤكدة (5 شموع بعدها) في آخر 250 يومًا، تُجمع في مناطق."""
    n = len(c); a = max(0, n - 250); h_, l_, c_, v_ = (np.asarray(x, float)[a:] for x in (h, l, c, v)); m = len(c_); P = []
    for i in range(5, m - 5):
        if h_[i] == h_[i - 5:i + 6].max(): P.append((h_[i], i))
        if l_[i] == l_[i - 5:i + 6].min(): P.append((l_[i], i))
    px = c_[-1]; tol = max(.012, min(.03, .6 * atr / px)) if atr == atr else .015; P.sort(); Z = []
    for p, i in P:
        if Z and p / (Z[-1]["s"] / Z[-1]["n"]) < 1 + tol: Z[-1]["s"] += p; Z[-1]["n"] += 1; Z[-1]["i"] = max(Z[-1]["i"], i)
        else: Z.append({"s": p, "n": 1, "i": i})
    Z = [(z["s"] / z["n"], z["n"]) for z in Z]; sup = sorted([z for z in Z if z[0] < px * .999], reverse=True); res = sorted(z for z in Z if z[0] > px * 1.001)
    hist, ed = np.histogram(c_, bins=24, weights=np.nan_to_num(v_)); vp = [(float((ed[k] + ed[k + 1]) / 2)) for k in np.argsort(hist)[::-1][:3]] if hist.sum() > 0 else []
    H, L, C = h_[-1], l_[-1], c_[-1]; pp = (H + L + C) / 3; hi, lo = h_.max(), l_.min(); up = int(h_.argmax()) > int(l_.argmin()); R = hi - lo
    fib = [hi - R * f if up else lo + R * f for f in (.236, .382, .5, .618, .786)]; ext = [hi + R * .272, hi + R * .618] if up else [lo - R * .272, lo - R * .618]
    return {"s": [[float(p), int(k)] for p, k in sup[:4]], "r": [[float(p), int(k)] for p, k in res[:4]], "vp": vp, "pp": [pp, 2 * pp - L, 2 * pp - H, pp + H - L, pp - H + L], "fib": fib, "ext": [e for e in ext if e > 0], "hi": float(hi), "lo": float(lo), "fu": up}
