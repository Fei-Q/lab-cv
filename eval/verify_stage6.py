"""Verify public Stage 6 file fingerprints, original training code identity and optional private exports."""
import argparse, hashlib, json, pathlib, zipfile
root = pathlib.Path(__file__).resolve().parent
sha = lambda b: hashlib.sha256(b).hexdigest()
def check(ok, detail):
    if not ok:
        raise SystemExit("FAILED: " + str(detail))
def source_hash(d, schema):
    if schema == "stage6e-v1":
        names = ['audit.py','build.py','common.py','compare.py','config.json','focus.py','gpu.py','label_cleanup.py','prepare.py','report.py','run_queue.py','reference/finebio_vocabulary_v1.json']
        return sha(json.dumps({name:sha((d/name).read_bytes()) for name in names}, ensure_ascii=False, separators=(",",":")).encode())
    paths = sorted([*d.glob("*.py"), d/"config.json", d/"reference/finebio_vocabulary_v1.json"])
    return sha(json.dumps({p.name:sha(p.read_bytes()) for p in paths}, ensure_ascii=False, separators=(",",":")).encode())
p = argparse.ArgumentParser(__doc__)
p.add_argument("--private-dir", type=pathlib.Path, help="optional directory of original ZIP exports")
a = p.parse_args()
for line in (root/"STAGE6_SHA256SUMS.txt").read_text().splitlines():
    digest, name = line.split("  ",1)
    check(sha((root/name).read_bytes()) == digest, name)
for d in sorted(root.glob("*_stage6*")):
    for plan in (d/"results").rglob("plan.json"):
        record=json.loads(plan.read_text())
        check(source_hash(d/"source", record.get("schema"))==record["code_hash"], plan)
    if a.private_dir:
        for rec in json.loads((d/"private_archive_receipts.json").read_text()):
            f=a.private_dir/rec["archive"]
            if not f.exists():
                print("PRIVATE ARCHIVE NOT PROVIDED:", f.name)
                continue
            check(sha(f.read_bytes())==rec["sha256"], f)
            with zipfile.ZipFile(f) as z:
                for n,r in rec.get("members",{}).items():
                    check(sha(z.read(n))==r["sha256"], n)
            print("Verified:", f.name)
print("Stage 6 public checksums and original training code identities verified.")
