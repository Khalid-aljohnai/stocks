"""أخبار المرشحين الأعلى درجة وأكبر الشركات. يحدث out/v2/news.json بعد build.py. فشل الأخبار لا يوقف التحديث."""
import json, pathlib, re, time
import yfinance as yf
O = pathlib.Path("out/v2"); I = json.loads((O / "index.json").read_text()); c = {k: i for i, k in enumerate(I["cols"])}; out, todo = {}, []
for m, n in (("sa", 30), ("us", 30)):
    R = [r for r in I["rows"][m] if r[c["k"]] == "eq"]
    top = sorted([r for r in R if r[c["cls"]] in ("strong", "buy")], key=lambda r: -r[c["score"]])[:n] + sorted(R, key=lambda r: -(r[c["mc"]] or 0))[:15]
    todo += [(r[0], r[0] + (".SR" if m == "sa" else "")) for r in top]
fail = 0
for s, y in dict(todo).items():
    if fail > 5: print("توقف جلب الأخبار"); break
    try:
        it = []
        for n in yf.Ticker(y).news or []:
            x = n.get("content") or n; u = (x.get("canonicalUrl") or {}).get("url") or x.get("link")
            if x.get("title") and u and u.startswith("https://"): it.append({"t": x["title"], "u": u, "d": str(x.get("pubDate") or "")[:10], "p": (x.get("provider") or {}).get("displayName", "")})
        out[s] = it[:5]; fail = 0
    except Exception as e: fail += 1; print("news", s, str(e)[:80]); time.sleep(3)
    time.sleep(.3)
(O / "news.json").write_text(json.dumps(out, ensure_ascii=False)); print("news", sum(map(len, out.values())))
