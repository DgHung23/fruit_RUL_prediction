"""List a public Drive folder via embeddedfolderview and download new files via uc?export=download.
usage: python3 -I listdl.py ROOT_ID DEST_DIR"""
import re, sys, os, time, urllib.request, html, concurrent.futures as cf
ROOT, DEST = sys.argv[1], sys.argv[2]
def get(url, tries=4):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r: return r.read()
        except Exception as e:
            if i == tries-1: raise
            time.sleep(2*(i+1))
def listing(fid):
    h = get(f"https://drive.google.com/embeddedfolderview?id={fid}").decode('utf8','replace')
    out = []
    for m in re.finditer(r'<a href="https://drive.google.com/(drive/folders|file/d)/([^/"?]+)[^"]*".*?flip-entry-title">([^<]*)<', h, re.S):
        out.append((m.group(1).startswith('drive'), m.group(2), html.unescape(m.group(3))))
    return out
def want(rel):
    if rel.startswith('thermal/'): return rel.endswith('_temp.npy')
    if rel.startswith('env/'): return False
    return True
jobs = []
def walk(fid, rel):
    for isdir, cid, name in listing(fid):
        r = f"{rel}{name}"
        if isdir:
            if r in ('env',): continue
            walk(cid, r + '/')
        elif want(r):
            jobs.append((cid, r))
walk(ROOT, '')
print('listed', len(jobs), flush=True)
TOP = {'env.csv','events.log','manifest.csv','README.txt','session.json','timestamp.csv'}
def dl(job):
    cid, r = job
    p = os.path.join(DEST, r)
    if os.path.exists(p) and os.path.getsize(p) > 0 and r not in TOP: return 0
    os.makedirs(os.path.dirname(p), exist_ok=True)
    b = get(f"https://drive.usercontent.google.com/download?id={cid}&export=download&confirm=t")
    with open(p + '.part', 'wb') as f: f.write(b)
    os.replace(p + '.part', p); return 1
n = 0
with cf.ThreadPoolExecutor(8) as ex:
    for k in ex.map(dl, jobs): n += k
print('downloaded', n, flush=True)
