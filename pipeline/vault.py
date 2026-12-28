"""تشفير بيانات الموقع والحالة بكلمة المرور SITE_PASSWORD (سر في GitHub). لا يُكتب أي سعر دون تشفير.
الصيغة: iv بطول 12 ثم AES-256-GCM لمحتوى gzip، واسم الملف مربوط بالتشفير. المفتاح من PBKDF2-SHA256.
"""
import base64, gzip, hashlib, io, json, os, pathlib, sys, tarfile, unicodedata
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
IT = 600_000
S = pathlib.Path(os.environ.get("STATE_DIR", "state"))
OAEP = padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None)

def key(create=False):
    pw = unicodedata.normalize("NFC", os.environ.get("SITE_PASSWORD", "").strip())
    if len(pw) < 12: sys.exit("كلمة المرور SITE_PASSWORD غير موجودة أو أقصر من 12 خانة.")
    f = S / "salt.txt"
    if not f.exists():
        if not create: sys.exit("لا يوجد ملف salt. شغّل التحديث الكامل أولًا.")
        S.mkdir(exist_ok=True); f.write_text(base64.b64encode(os.urandom(16)).decode())
    k = hashlib.pbkdf2_hmac("sha256", pw.encode(), base64.b64decode(f.read_text()), IT, 32); c = S / "check.enc"
    if c.exists():
        try: dec(k, "check", c.read_bytes())
        except Exception: sys.exit("كلمة المرور تغيرت عن التي شُفّرت بها البيانات. أعد القديمة، أو اطلب نقل السجل إلى كلمة جديدة. لم يُحذف شيء.")
    elif create: c.write_bytes(enc(k, "check", b"ok"))
    return k
def enc(k, name, data):
    iv = os.urandom(12); return iv + AESGCM(k).encrypt(iv, gzip.compress(data, 9, mtime=0), name.encode())
def dec(k, name, b): return gzip.decompress(AESGCM(k).decrypt(b[:12], b[12:], name.encode()))
def save(k, name, data): f = S / (name + ".enc"); f.parent.mkdir(parents=True, exist_ok=True); f.write_bytes(enc(k, name, data))
def load(k, name): return dec(k, name, (S / (name + ".enc")).read_bytes())
def has(name): return (S / (name + ".enc")).exists()

# نقل السجل السابق مرة واحدة: يُغلَّف بمفتاح عام، ولا يفتحه إلا من يملك كلمة المرور
def keygen(k):
    p = rsa.generate_private_key(public_exponent=65537, key_size=3072)
    save(k, "seed_key", p.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    (S / "seed_pub.pem").write_bytes(p.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo))
def seal(pub, src, out):
    b = io.BytesIO()
    with tarfile.open(fileobj=b, mode="w") as t:
        for f in sorted(pathlib.Path(src).rglob("*.json")): t.add(f, str(f.relative_to(src)))
    k = os.urandom(32); w = serialization.load_pem_public_key(pathlib.Path(pub).read_bytes()).encrypt(k, OAEP)
    pathlib.Path(out).write_bytes(w + enc(k, "seed", b.getvalue()))
def unseal(k, f):
    p = serialization.load_pem_private_key(load(k, "seed_key"), None); b = pathlib.Path(f).read_bytes(); n = p.key_size // 8
    with tarfile.open(fileobj=io.BytesIO(dec(p.decrypt(b[:n], OAEP), "seed", b[n:]))) as t:
        for m in t.getmembers(): save(k, m.name.removesuffix(".json"), t.extractfile(m).read())
if __name__ == "__main__" and sys.argv[1:2] == ["seal"]: seal(*sys.argv[2:5])
