"""طبقة البيانات: قائمة الأسهم، الأسعار اليومية OHLCV لخمس سنوات، القطاعات، القوائم المالية.
المزوّد الحالي: Yahoo Finance عبر yfinance (غير رسمي، نهاية يوم/متأخر، للاستخدام الشخصي).
لتبديل المزوّد: اكتب صنفًا له نفس الدوال universe / prices / fundamentals / index وغيّر PROVIDERS.
الناتج: work/px.pkl و work/meta.json و work/fund.json و work/quality.json
"""
import json, pathlib, pickle, sys, time, datetime as dt
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, yfinance as yf
from yfinance import EquityQuery as Q
W = pathlib.Path("work"); W.mkdir(exist_ok=True)
US_MIN_CAP = 300_000_000
MIN_OK = {"sa": 250, "us": 2500}
FUND_MAX_AGE_DAYS = 7
ETFS = "SPY QQQ DIA IWM VTI VOO IVV VEA VWO EEM EFA AGG BND TLT IEF LQD HYG GLD SLV USO XLK XLF XLE XLV XLI XLY XLP XLU XLB XLRE XLC SMH SOXX ARKK VNQ SCHD VIG VUG VTV KSA HLAL SPUS".split()
INDICES = {"us": {"^GSPC": "S&P 500", "^IXIC": "NASDAQ", "^NDX": "NASDAQ 100", "^DJI": "Dow Jones"},
           "sa": {"^TASI.SR": "تاسي", "9400.SR": "صندوق يقين 30"}}
LOG = []
def log(level, msg):
    LOG.append({"t": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "level": level, "msg": msg}); print(level, msg, flush=True)
def retry(fn, n=4):
    for i in range(n):
        try: return fn()
        except Exception as e:
            if i == n - 1: raise
            log("warn", f"إعادة محاولة: {type(e).__name__}: {str(e)[:120]}"); time.sleep(15 * (i + 1))

class Yahoo:
    base = {"sa": Q("eq", ["region", "sa"]),
            "us": Q("and", [Q("eq", ["region", "us"]), Q("is-in", ["exchange", "NMS", "NYQ", "NGM", "NCM", "ASE"]), Q("gt", ["intradaymarketcap", US_MIN_CAP])])}
    def universe(self, m):
        out, off = {}, 0
        while True:
            r = retry(lambda: yf.screen(self.base[m], offset=off, size=250, sortField="intradaymarketcap", sortAsc=False))
            for q in r.get("quotes", []):
                if q.get("quoteType") == "EQUITY": out[q["symbol"]] = q
            off += 250
            if not r.get("quotes") or off >= r.get("total", 0): return out
            time.sleep(.5)
    def prices(self, syms):
        return retry(lambda: yf.download(syms, period="5y", interval="1d", group_by="ticker", auto_adjust=True, progress=False, threads=4))
    def fundamentals(self, s):
        i = yf.Ticker(s).info
        k = {"sector": "sector", "industry": "industry", "roe": "returnOnEquity", "de": "debtToEquity", "rg": "revenueGrowth", "eg": "earningsGrowth", "fcf": "freeCashflow",
             "rev": "totalRevenue", "pm": "profitMargins", "cr": "currentRatio", "fc": "financialCurrency", "beta": "beta", "mrq": "mostRecentQuarter"}
        return {a: i.get(b) for a, b in k.items() if i.get(b) is not None}
    def index(self, s): return retry(lambda: yf.Ticker(s).history(period="5y"))
PROVIDERS = {"sa": Yahoo(), "us": Yahoo()}

CLOSE = {"sa": ("Asia/Riyadh", 15, 30), "us": ("America/New_York", 16, 20)}   # بعد هذا الوقت يُعتمد إغلاق اليوم
def closed(df, m):
    """يحذف شمعة اليوم إذا كانت جلسة السوق لم تنتهِ، حتى لا يُسجّل سعر لحظي على أنه إغلاق."""
    tz, hh, mm = CLOSE[m]; now = pd.Timestamp.now(tz=tz); day = now.normalize() if (now.hour, now.minute) >= (hh, mm) else now.normalize() - pd.Timedelta(days=1)
    return df[df.index.strftime("%Y-%m-%d") <= day.strftime("%Y-%m-%d")]
def clean(df, m, s, bad):
    df = closed(df, m)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
    n0 = len(df); df = df[~df.index.duplicated(keep="last")]; bad["dup"] += n0 - len(df)
    df = df[df.Close > 0].copy()
    miss = df[["Open", "High", "Low"]].isna().any(axis=1) | (df[["Open", "High", "Low"]] <= 0).any(axis=1)
    bad["ohl_missing"] += int(miss.sum()); df = df[~miss]
    bad["range"] += int(((df.High < df[["Open", "Close"]].max(axis=1) * .999) | (df.Low > df[["Open", "Close"]].min(axis=1) * 1.001)).sum())
    df["High"] = df[["High", "Open", "Close"]].max(axis=1); df["Low"] = df[["Low", "Open", "Close"]].min(axis=1)
    r = df.Close.pct_change()
    spike = (r.abs() > .6) & ((df.Close.shift(-1) / df.Close.shift(1) - 1).abs() < .15)
    bad["spike"] += int(spike.sum()); return df[~spike]

def main():
    px, meta, quality = {}, [], {}
    for m, P in PROVIDERS.items():
        u = P.universe(m)
        if m == "us":
            for e in ETFS: u.setdefault(e, {"symbol": e, "quoteType": "ETF", "shortName": e})
        syms = list(u); frames, bad, short = {}, dict(dup=0, ohl_missing=0, range=0, spike=0), 0
        for k in range(0, len(syms), 100):
            part = syms[k:k + 100]; df = P.prices(part)
            for s in part:
                try: d = clean(df[s], m, s, bad)
                except KeyError: continue
                if len(d) < 60: short += 1; continue
                frames[s] = d
            time.sleep(1)
        cal = pd.Series(np.concatenate([f.index.strftime("%Y-%m-%d") for f in frames.values()])).value_counts()
        dates = sorted(cal[cal > len(frames) * .05].index); di = {d: i for i, d in enumerate(dates)}
        ids = list(frames); A = {c: np.full((len(ids), len(dates)), np.nan, np.float32) for c in "OHLCV"}
        for i, s in enumerate(ids):
            f = frames[s]; j = np.array([di.get(x, -1) for x in f.index.strftime("%Y-%m-%d")]); ok = j >= 0
            for c, n in zip("OHLCV", ["Open", "High", "Low", "Close", "Volume"]): A[c][i, j[ok]] = f[n].values[ok]
        px[m] = {"dates": dates, "ids": ids, **A}
        last = dates[-1]; stale = int(np.isnan(A["C"][:, -5:]).all(axis=1).sum())
        for i, s in enumerate(ids):
            q = u[s]; lastd = dates[int(np.where(~np.isnan(A["C"][i]))[0][-1])]
            name = q.get("longName") or q.get("shortName") or s
            meta.append({"y": s, "id": s.replace(".SR", ""), "m": m, "name": name, "k": "etf" if s in ETFS and m == "us" else "reit" if m == "sa" and "REIT" in name.upper() else "eq",
                         "mc": q.get("marketCap"), "pe": q.get("trailingPE"), "fpe": q.get("forwardPE"), "eps": q.get("epsTrailingTwelveMonths"), "pb": q.get("priceToBook"),
                         "dy": q.get("dividendYield"), "ex": q.get("fullExchangeName"), "cur": q.get("currency"), "ed": q.get("earningsTimestampStart"), "ede": q.get("isEarningsDateEstimate"), "last": lastd})
        if len(ids) < MIN_OK[m]: sys.exit(f"بيانات ناقصة للسوق {m}: {len(ids)} فقط. لن يُنشر تحديث ناقص.")
        ix = {}
        for s, n in INDICES[m].items():
            try: h = closed(P.index(s), m); ix[s] = {"name": n, "d": list(h.index.strftime("%Y-%m-%d")), "c": [round(float(x), 2) for x in h.Close]}
            except Exception as e: log("error", f"المؤشر {n}: {str(e)[:100]}")
        px[m]["ix"] = ix
        quality[m] = {"symbols": len(syms), "priced": len(ids), "short": short, "stale": stale, "last": last, "days": len(dates), **bad}
        log("info", f"{'السعودي' if m == 'sa' else 'الأمريكي'}: {len(ids)} رمزًا بأسعار حتى {last}")
    pickle.dump(px, open(W / "px.pkl", "wb")); (W / "meta.json").write_text(json.dumps(meta, ensure_ascii=False))
    (W / "quality.json").write_text(json.dumps({"at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "m": quality, "log": LOG[-60:]}, ensure_ascii=False))

def funds(minutes):
    """القوائم المالية: الأقدم والأكبر أولًا، وتتوقف عند حد المصدر أو انتهاء الوقت، وتُكمل في التشغيل التالي."""
    f = W / "fund.json"; fund = json.loads(f.read_text()) if f.exists() else {}; meta = json.loads((W / "meta.json").read_text()); now = time.time(); end = now + minutes * 60; bad = 0; got = 0
    todo = [q for q in meta if q["k"] != "etf" and now - fund.get(q["y"], {}).get("at", 0) > FUND_MAX_AGE_DAYS * 86400]
    todo.sort(key=lambda q: (q["y"] in fund, q["m"] != "sa", -(q["mc"] or 0)))
    def one(q):
        try: return q["y"], PROVIDERS[q["m"]].fundamentals(q["y"])
        except Exception as e: return q["y"], str(e)[:80]
    with ThreadPoolExecutor(3) as ex:
        for k in range(0, len(todo), 30):
            if time.time() > end or bad >= 3: break
            R = list(ex.map(one, todo[k:k + 30])); ok = [(s, r) for s, r in R if isinstance(r, dict) and len(r) > 2]
            for s, r in ok: fund[s] = {**r, "at": int(time.time())}
            got += len(ok); bad = bad + 1 if len(ok) < 5 else 0
            if len(ok) < 5: time.sleep(45)
            time.sleep(.5)
    f.write_text(json.dumps(fund, ensure_ascii=False)); q = json.loads((W / "quality.json").read_text())
    for m in ("sa", "us"): q["m"][m]["fund"] = sum(1 for x in meta if x["m"] == m and x["y"] in fund)
    msg = f"القوائم المالية: {got} جديدة من {len(todo)} مطلوبة"; q["log"].append({"t": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "level": "warn" if bad >= 3 else "info", "msg": msg + ("، وتوقف الجلب عند حد المصدر" if bad >= 3 else "")}); (W / "quality.json").write_text(json.dumps(q, ensure_ascii=False)); print(msg, bad)
if sys.argv[1:2] == ["fund"]: funds(float(sys.argv[2]) if len(sys.argv) > 2 else 10)
else: main()
