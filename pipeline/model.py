"""التوقع: قاعدة أساس مقابل انحدار لوجستي وتعزيز متدرج وخليط، باختبار متقدم زمنيًا (walk-forward) مع فاصل يمنع التسرب.
python model.py full   ← اختبار كامل + تدريب نهائي (أسبوعيًا)
python model.py daily  ← تدريب نهائي وتوقع فقط، ويستخدم نتائج الاختبار المحفوظة work/accuracy.json
"""
import json, pickle, sys, time, warnings, pathlib
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from indicators import *
warnings.filterwarnings("ignore"); W = pathlib.Path("work"); H = [1, 3, 5, 10, 20, 63]; STEP = 3; COST = {"sa": .0031, "us": .0020}
RANK = [FEATS.index(k) for k in ("r5", "r20", "r60", "v20", "lto", "rsi", "dh")]; rng = np.random.default_rng(7)
def one(a):
    o, h, l, c, v = a; ok = ~np.isnan(c); n = len(c)
    F = np.full((n, len(FEATS)), np.nan, np.float32); Y = np.full((n, len(H)), np.nan, np.float32); X10 = np.full(n, np.nan, np.float32); S = None
    if ok.sum() >= 60:
        o2, h2, l2, c2, v2 = (x[ok].astype(float) for x in a); I = indicators(o2, h2, l2, c2, v2); F[ok] = features(c2, v2, I); s = signals(o2, h2, l2, c2, v2, I); m = len(c2); idx = np.where(ok)[0]
        for j, k in enumerate(H):
            if m > k: Y[idx[:m - k], j] = c2[k:] / c2[:-k] - 1
        if m > 11: X10[idx[:m - 10]] = c2[10:] / o2[1:m - 9] - 1          # دخول بافتتاح اليوم التالي
        S = {}
        for k, z in s.items(): e = z & ~np.r_[False, z[:-1]]; S[k] = idx[np.where(e)[0]].astype(np.int32)
    return F, Y, X10, S
def prep(p):
    n = len(p["ids"]); it = [tuple(p[c][i] for c in "OHLCV") for i in range(n)]
    with Pool(2) as P: R = P.map(one, it, chunksize=40)
    return np.stack([r[0] for r in R]), np.stack([r[1] for r in R]), np.stack([r[2] for r in R]), [r[3] for r in R]
def market(p):
    C = pd.DataFrame(p["C"].T); r = np.log(C.ffill(limit=5)).diff(); m = r.clip(-.2, .2).mean(axis=1).fillna(0); s = m.cumsum(); ab = (C > C.rolling(50).mean()).where(C.notna()).mean(axis=1)
    return np.column_stack([s.diff(5), s.diff(20), s.diff(60), m.rolling(20).std(), ab, s - s.rolling(200, min_periods=60).mean()]).astype(np.float32)
def design(F, M, t):
    X = F[:, t]; R = np.full((len(X), len(RANK)), np.nan, np.float32)
    for j, k in enumerate(RANK):
        z = ~np.isnan(X[:, k])
        if z.sum() > 5: R[z, j] = rankdata(X[z, k]) / z.sum()
    return np.hstack([X, R, np.repeat(M[t][None], len(X), 0)])
sig = lambda x: 1 / (1 + np.exp(-x)); lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
class LR:
    def fit(s, X, y): s.md = np.nanmedian(X, 0); Z = np.where(np.isnan(X), s.md, X); s.a, s.b = np.percentile(Z, 1, 0), np.percentile(Z, 99, 0); Z = np.clip(Z, s.a, s.b); s.m, s.sd = Z.mean(0), Z.std(0) + 1e-9; s.k = LogisticRegression(C=.01, max_iter=200).fit((Z - s.m) / s.sd, y); return s
    def p(s, X): Z = np.clip(np.where(np.isnan(X), s.md, X), s.a, s.b); return s.k.predict_proba((Z - s.m) / s.sd)[:, 1]
class GB:
    def fit(s, X, y): s.k = HistGradientBoostingClassifier(max_iter=100, learning_rate=.05, max_leaf_nodes=15, min_samples_leaf=max(200, len(y) // 300), l2_regularization=10, early_stopping=False, random_state=7).fit(X, y); return s
    def p(s, X): return s.k.predict_proba(X)[:, 1]
def sub(i, n): return i if len(i) <= n else np.sort(rng.choice(i, n, replace=False))
def platt(p, y):
    k = LogisticRegression(C=1e3).fit(lg(p)[:, None], y); a, b = float(k.coef_[0, 0]), float(k.intercept_[0])
    return (a, b) if a > 0 else (0., float(lg(np.array([y.mean()]))[0]))
def met(p, y, b, r):
    d = p >= .5; tp, fp, fn = (d & y).sum(), (d & ~y).sum(), (~d & y).sum(); pr, rc = tp / max(1, tp + fp), tp / max(1, tp + fn); br, bb = ((p - y) ** 2).mean(), ((b - y) ** 2).mean()
    return dict(n=int(len(y)), up=float(y.mean()), acc=float((d == y).mean()), base_acc=float(((b >= .5) == y).mean()), prec=float(pr), rec=float(rc), f1=float(2 * pr * rc / max(1e-9, pr + rc)), auc=float(roc_auc_score(y, p)), brier=float(br), base=float(bb), skill=float(1 - br / bb))
def sim(P, T, S_, R, h, cost, univ):
    """محاكاة: أعلى 20 سهمًا احتمالًا، أوزان متساوية، إعادة توازن كل h يومًا دون تداخل."""
    ts = np.unique(T); pick, last = [], -999
    for t in ts:
        if t - last < h: continue
        k = T == t
        if k.sum() < 60: continue
        o = np.argsort(-P[k])[:20]; pick.append((int(t), float(np.clip(R[k][o], -.9, 3).mean() - cost), float(np.clip(R[k], -.9, 3).mean()), np.clip(R[k][o], -.9, 3) - cost)); last = t
    if len(pick) < 5: return None
    a, b = np.array([x[1] for x in pick]), np.array([x[2] for x in pick]); al = np.concatenate([x[3] for x in pick]); eq, be = np.cumprod(1 + a), np.cumprod(1 + b); yr = 252 / h; w, ls = al[al > 0], al[al <= 0]
    dd = lambda e: float((e / np.maximum.accumulate(np.r_[1, e])[1:] - 1).min()); sh = lambda x: float(x.mean() / (x.std(ddof=1) + 1e-9) * yr ** .5)
    return dict(periods=len(a), ret=float(eq[-1] - 1), bench=float(be[-1] - 1), ann=float(eq[-1] ** (yr / len(a)) - 1), bann=float(be[-1] ** (yr / len(a)) - 1), dd=dd(eq), bdd=dd(be), sharpe=sh(a), bsharpe=sh(b), win=float((al > 0).mean()), aw=float(w.mean()) if len(w) else 0, al=float(ls.mean()) if len(ls) else 0, pf=float(w.sum() / max(1e-9, -ls.sum())), t=float((a - b).mean() / ((a - b).std(ddof=1) / len(a) ** .5 + 1e-12)), eq=[round(float(x), 4) for x in eq], beq=[round(float(x), 4) for x in be], ti=[x[0] for x in pick])
def study(X10, Sg, dates, Hi):
    base = np.nanmean(np.clip(X10, -.9, 2), axis=0); bw = np.nanmean(np.where(np.isnan(X10), np.nan, X10 > 0)); out = {}
    for k in Sg[[i for i, s in enumerate(Sg) if s][0]]:
        r, t = [], []
        for i, s in enumerate(Sg):
            if s and len(s[k]): x = X10[i, s[k]]; z = ~np.isnan(x); r.append(x[z]); t.append(s[k][z])
        r = np.clip(np.concatenate(r), -.9, 2) if r else np.array([]); 
        if len(r) < 30: out[k] = {"n": int(len(r))}; continue
        t = np.concatenate(t); ex = r - base[t]; g = pd.Series(ex).groupby(t // 10).mean()    # تجميع أسبوعين لتخفيف الارتباط
        out[k] = dict(n=int(len(r)), win=float((r > 0).mean()), avg=float(r.mean()), ex=float(ex.mean()), t=float(g.mean() / (g.std(ddof=1) / len(g) ** .5 + 1e-12)))
    return {"base_win": float(bw), "base_avg": float(np.nanmean(base)), "s": out}
def run(m, p, mode, acc):
    t0 = time.time(); F, Y, X10, Sg = prep(p); M = market(p); D = len(p["dates"]); n = len(p["ids"]); grid = np.arange(205, D, STEP); print(m, "features", round(time.time() - t0), flush=True)
    X = np.stack([design(F, M, t) for t in grid], 1); XX = X.reshape(-1, X.shape[-1]); T = np.tile(grid, n); V = ~np.isnan(XX[:, FEATS.index("r60")]); cap = 250000; hz = {}; now = design(F, M, D - 1)
    val = ~np.isnan(p["C"][:, -1]) if m == "us" else ~np.isnan(p["C"][:, -3:]).all(axis=1); vs = np.nanstd(np.diff(np.log(np.where(p["C"] > 0, p["C"], np.nan)), axis=1), axis=1)
    preds = {}; folds = [(a, min(a + 63, D)) for a in range(D - 63 * 9, D, 63)]
    for j, h in enumerate(H):
        yr = Y[:, grid, j].reshape(-1); G = V & ~np.isnan(yr); y = yr > 0; sg = np.maximum(XX[:, FEATS.index("v60")], .003) * h ** .5
        if mode == "full":
            O = {k: [] for k in ("lr", "gb", "mix")}; oi, ob, of = [], [], []
            for q, (a, b) in enumerate(folds):
                tr = sub(np.where(G & (T < a - h - 5))[0], cap); te = np.where(G & (T >= a) & (T < b))[0]
                if len(te) < 200: continue
                l, g = LR().fit(XX[tr], y[tr]).p(XX[te]), GB().fit(XX[tr], y[tr]).p(XX[te]); raw = {"lr": l, "gb": g, "mix": sig((lg(l) + lg(g)) / 2)}; ob.append(np.full(len(te), y[tr].mean())); oi.append(te); of.append(np.full(len(te), q))
                for k in raw: O[k].append(raw[k])
            idx, B, FQ = np.concatenate(oi), np.concatenate(ob), np.concatenate(of); yy = y[idx]; res, cal = {}, {}
            for k in O:
                r = np.concatenate(O[k]); c = np.full(len(r), np.nan)
                for q in np.unique(FQ)[1:]:
                    past = (FQ < q) & (T[idx] < folds[q][0] - h)      # المعايرة من نتائج اكتملت قبل بداية فترة الاختبار
                    if past.sum() > 500: A, B0 = platt(r[past], yy[past]); z = FQ == q; c[z] = sig(A * lg(r[z]) + B0)
                cal[k] = c
            z = ~np.isnan(cal["lr"])
            for q in np.unique(FQ)[1:]: B[FQ == q] = yy[(FQ < q) & (T[idx] < folds[q][0] - h)].mean()      # خط الأساس يحصل على نفس المعلومات الحديثة التي حصلت عليها المعايرة
            for k in cal:
                e = met(cal[k][z], yy[z], B[z], yr[idx][z]); fs = [1 - ((cal[k][w] - yy[w]) ** 2).mean() / ((B[w] - yy[w]) ** 2).mean() for w in (z & (FQ == q) for q in np.unique(FQ[z]))]; e["folds_pos"] = float(np.mean(np.array(fs) > 0)); e["folds"] = [round(float(x), 5) for x in fs]
                nz = np.where(z & (yr[idx] != 0))[0]; dy = [(roc_auc_score(yy[w], cal[k][w]), len(w)) for w in (nz[T[idx][nz] == t] for t in np.unique(T[idx][nz])[::max(1, h // STEP)]) if len(w) > 60 and 0 < yy[w].mean() < 1]
                e["xauc"] = float(np.mean([a for a, _ in dy])); e["xt"] = float((e["xauc"] - .5) / (np.std([a for a, _ in dy], ddof=1) / len(dy) ** .5 + 1e-9)); res[k] = e
            best = max(res, key=lambda k: res[k]["skill"]); proven = res[best]["skill"] > .001 and res[best]["folds_pos"] >= .6 and res[best]["xauc"] > .51 and res[best]["xt"] > 2; P, Yz, Rz, Tz = cal[best][z], yy[z], yr[idx][z], T[idx][z]
            ed = np.unique(np.quantile(P, np.linspace(0, 1, 11))); bi = np.clip(np.digitize(P, ed[1:-1]), 0, len(ed) - 2); bins = [dict(p=float(P[bi == k].mean()), a=float(Yz[bi == k].mean()), n=int((bi == k).sum())) for k in range(len(ed) - 1) if (bi == k).any()]
            Zr = np.clip(Rz / sg[idx][z], -8, 8); ter = np.quantile(P, [1 / 3, 2 / 3]); tb = np.digitize(P, ter); qs = [[float(x) for x in np.quantile(Zr[tb == k], [.1, .25, .5, .75, .9])] + [float(Zr[tb == k].mean())] if (tb == k).sum() > 100 else [float(x) for x in np.quantile(Zr, [.1, .25, .5, .75, .9])] + [float(Zr.mean())] for k in range(3)]
            er = np.array([qs[k][5] for k in tb]) * sg[idx][z]; zc = np.median(Rz); up = M[Tz, 5] > 0
            info = dict(h=h, models=res, best=best, proven=bool(proven), calib=bins, ece=float(sum(b["n"] * abs(b["p"] - b["a"]) for b in bins) / len(P)), mae=float(np.abs(Rz - er).mean()), mae0=float(np.abs(Rz - zc).mean()), rmse=float(((Rz - er) ** 2).mean() ** .5), rmse0=float(((Rz - Rz.mean()) ** 2).mean() ** .5),
                        cover=float(((Rz >= np.array([qs[k][0] for k in tb]) * sg[idx][z]) & (Rz <= np.array([qs[k][4] for k in tb]) * sg[idx][z])).mean()), ter=[float(x) for x in ter], qs=qs, platt={k: platt(np.concatenate(O[k]), yy) for k in O}, base=float(yy.mean()), sim=sim(P, Tz, None, Rz, h, COST[m], None) if h >= 5 else None,
                        regime={nm: (met(P[w], Yz[w], B[z][w], Rz[w]) if w.sum() > 500 and 0 < Yz[w].mean() < 1 else None) for nm, w in (("up", up), ("down", ~up))}, frm=p["dates"][int(Tz.min())], to=p["dates"][int(Tz.max())])
            if info["sim"]: info["sim"]["ti"] = [p["dates"][t] for t in info["sim"]["ti"]]
        else: info = acc[m]["h"][str(h)]
        tr = sub(np.where(G)[0], cap); k = info["best"]; r = None
        if k in ("lr", "mix"): l = LR().fit(XX[tr], y[tr]).p(now); r = l
        if k in ("gb", "mix"): g = GB().fit(XX[tr], y[tr]).p(now); r = g if k == "gb" else sig((lg(l) + lg(g)) / 2)
        A, B0 = info["platt"][k]; pr = sig(A * lg(r) + B0); pr = pr if info["proven"] else np.full(n, info["base"]) + .5 * (pr - info["base"]); pr[~val | np.isnan(now[:, FEATS.index("r60")])] = np.nan
        s = np.maximum(now[:, FEATS.index("v60")], .003) * h ** .5; tb = np.digitize(np.nan_to_num(pr, nan=.5), info["ter"]); qs = np.array(info["qs"])[tb]; preds[h] = dict(p=pr, lo=qs[:, 0] * s, mid=qs[:, 2] * s, hi=qs[:, 4] * s); hz[str(h)] = info
        b = info["models"][k]; print(m, h, k, "xauc %.3f t %.1f" % (b["xauc"], b["xt"]), "skill %.4f folds+ %.2f auc %.3f acc %.3f/%.3f proven %s ece %.3f" % (b["skill"], b["folds_pos"], b["auc"], b["acc"], b["base_acc"], info["proven"], info["ece"]), (info["sim"] or {}).get("ann"), (info["sim"] or {}).get("bann"), round(time.time() - t0), flush=True)
    return preds, {"h": hz, "study": study(X10, Sg, p["dates"], None) if mode == "full" else acc[m]["study"]}
if __name__ == "__main__":
    mode = sys.argv[1]; only = sys.argv[2:] or ["sa", "us"]; px = pickle.load(open(W / "px.pkl", "rb")); f = W / "accuracy.json"; acc = json.loads(f.read_text()) if f.exists() else {}
    pp = W / "preds.pkl"; PR = pickle.load(open(pp, "rb")) if pp.exists() else {}
    if mode == "full": acc["at"] = pd.Timestamp.now("UTC").isoformat()[:19] + "Z"
    for m in only: PR[m], acc[m] = run(m, px[m], mode, acc)
    pickle.dump(PR, open(pp, "wb")); f.write_text(json.dumps(acc))
