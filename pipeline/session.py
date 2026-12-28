"""سعر الجلسة السعودية: آخر سعر متاح من شموع 5 دقائق. منفصل عن الإغلاق ولا يدخل في أي توقع أو سجل."""
import json, os, pathlib, sys, logging
import pandas as pd, yfinance as yf
import vault as V
logging.getLogger("yfinance").setLevel(logging.CRITICAL)
k = V.key(); ids = json.loads((V.S / "sa.json").read_text()); now = pd.Timestamp.now(tz="Asia/Riyadh")
d = yf.download([*ids, "^TASI.SR"], period="1d", interval="5m", group_by="ticker", auto_adjust=False, progress=False, threads=6)
q, last = {}, None
for s in [*ids, "^TASI.SR"]:
    try: x = d[s].dropna(subset=["Close"])
    except KeyError: continue
    if x.empty: continue
    t = x.index[-1].tz_convert("Asia/Riyadh")
    if t.date() != now.date(): continue
    q[s.replace(".SR", "")] = [round(float(x.Close.iloc[-1]), 4), t.strftime("%H:%M"), round(float(x.High.max()), 4), round(float(x.Low.min()), 4)]; last = max(last or t, t)
print("priced", len(q), "last bar", last)
def out(v):
    f = os.environ.get("GITHUB_OUTPUT")
    if f: open(f, "a").write(f"push={v}\n")
if len(q) < 100: print("لا توجد جلسة اليوم أو البيانات ناقصة."); out("false"); sys.exit(0)
pathlib.Path("session").mkdir(exist_ok=True)
pathlib.Path("session/session.enc").write_bytes(V.enc(k, "session", json.dumps({"at": now.isoformat(timespec="seconds"), "d": str(now.date()), "t": last.strftime("%H:%M"), "q": q}, separators=(",", ":")).encode())); out("true")
