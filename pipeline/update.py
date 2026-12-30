"""التحديث الكامل: يفك الحالة، يجلب، يحسب، يفحص، ثم يكتب site/ مشفّرًا والحالة الجديدة في state/.
يتوقف دون نشر إذا نقصت البيانات أو تقلص السجل. FORCE=1 يعيد البناء حتى دون يوم تداول جديد.
"""
import datetime as dt, json, os, pathlib, shutil, subprocess, sys
import vault as V, tail as T
P = pathlib.Path(__file__).parent; W = pathlib.Path("work"); SITE = pathlib.Path("site"); FORCE = os.environ.get("FORCE") == "1"
def out(k, v):
    print(f"{k}={v}"); f = os.environ.get("GITHUB_OUTPUT")
    if f: open(f, "a").write(f"{k}={v}\n")
def run(*a, check=True): print("+", *a, flush=True); return subprocess.run([sys.executable, "-u", str(P / a[0]), *a[1:]], check=check, stdout=None)
k = V.key(create=True)
if not V.has("live"):
    seed = pathlib.Path("seed/seed.bin")
    if not V.has("seed_key"): V.keygen(k); out("deploy", "false"); out("state", "true"); sys.exit(0)
    if not seed.exists(): sys.exit("لا يوجد سجل أداء ولا ملف نقل. توقف حتى لا يبدأ سجل جديد بالخطأ.")
    V.unseal(k, seed)
(W / "log").mkdir(parents=True, exist_ok=True)
for n in ("fund", "accuracy", "live"): (W / f"{n}.json").write_bytes(V.load(k, n))
old = json.loads((W / "live.json").read_text()); lf = V.S / "last.json"; prev = json.loads(lf.read_text()) if lf.exists() else {}
run("fetch.py")
if prev and V.has("tail"): print("restored", T.restore(json.loads(V.load(k, "tail")), {m: v["last"] for m, v in prev.items()}))
q = json.loads((W / "quality.json").read_text())["m"]; now = {m: {"last": q[m]["last"], "n": q[m]["priced"]} for m in q}; print(now)
for m in now:
    if prev and now[m]["n"] < prev[m]["n"] * .9: sys.exit(f"عدد أسهم السوق {m} نقص أكثر من 10%. لم يُنشر شيء.")
    if prev and now[m]["last"] < prev[m]["last"]: sys.exit(f"تاريخ السوق {m} أقدم من المنشور. لم يُنشر شيء.")
if prev and not FORCE and all(now[m]["last"] == prev[m]["last"] for m in now):
    print("لا يوجد يوم تداول جديد."); out("deploy", "false"); out("state", "false"); sys.exit(0)
run("fetch.py", "fund", "8", check=False)
age = dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(json.loads((W / "accuracy.json").read_text())["at"].replace("Z", "+00:00"))
run("model.py", "full" if age.days >= 7 else "daily")
due = subprocess.run([sys.executable, str(P / "build.py"), "due"], check=True, capture_output=True, text=True).stdout.split()
for f in due:
    d = pathlib.Path(f).stem
    if V.has(f"log/{d}"): (W / "log" / f"{d}.json").write_bytes(V.load(k, f"log/{d}"))
if V.has("guide"): (W / "guide.json").write_bytes(V.load(k, "guide"))
run("build.py"); run("news.py", check=False); run("guide.py")
g1 = json.loads(pathlib.Path("out/v2/guide.json").read_text())
if V.has("guide"):
    g0 = json.loads((W / "guide.json").read_text()); g0 = {"sa": g0} if "paper" in g0 else g0
    if any(len(g1[m]["paper"][x]) < len(z["paper"][x]) or g1[m]["paper"]["start"] != z["paper"]["start"] for m, z in g0.items() for x in ("done", "eq")): sys.exit("سجل المرشد تقلص. لم يُنشر شيء.")
new = json.loads(pathlib.Path("out/v2/live.json").read_text())
if len(new["picks"]) < len(old["picks"]) or len(new["tasi"]) < len(old.get("tasi", [])) or any(v["n"] > new["agg"].get(a, {"n": 0})["n"] for a, v in old["agg"].items()): sys.exit("سجل الأداء تقلص. لم يُنشر شيء.")
# الموقع: واجهة عادية وبيانات مشفّرة فقط
shutil.rmtree(SITE, ignore_errors=True); shutil.copytree("web", SITE); (SITE / "data").mkdir()
for f in pathlib.Path("out/v2").glob("*.json"): (SITE / "data" / (f.stem + ".enc")).write_bytes(V.enc(k, f.stem, f.read_bytes()))
shutil.copy(V.S / "check.enc", SITE / "data/check.enc")
(SITE / "data/key.json").write_text(json.dumps({"salt": (V.S / "salt.txt").read_text(), "it": V.IT}))
V.save(k, "live", pathlib.Path("out/v2/live.json").read_bytes())
V.save(k, "guide", pathlib.Path("out/v2/guide.json").read_bytes())
for n in ("fund", "accuracy"): V.save(k, n, (W / f"{n}.json").read_bytes())
for f in pathlib.Path("out/v2/log").glob("*.json"):
    b = f.read_bytes(); n = f"log/{f.stem}"
    if not V.has(n) or V.load(k, n) != b: V.save(k, n, b)
import pickle
V.save(k, "tail", T.dump(pickle.load(open(W / "px.pkl", "rb"))))
lf.write_text(json.dumps(now)); (V.S / "sa.json").write_text(json.dumps([x["y"] for x in json.loads((W / "meta.json").read_text()) if x["m"] == "sa"]))
left = [f for f in SITE.rglob("*.json") if f.name != "key.json"]; assert not left, left
out("deploy", "true"); out("state", "true"); print("MB", round(sum(f.stat().st_size for f in SITE.rglob("*") if f.is_file()) / 1e6, 1))
