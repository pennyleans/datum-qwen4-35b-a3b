"""Fetch only the pinned public Muse Glimmer text release. No credentials or remote code."""
from pathlib import Path
import hashlib, json, subprocess, sys, os
from concurrent.futures import ThreadPoolExecutor
PINS=json.loads(Path(__file__).with_name('pins.json').read_text())
def check(f, item):
    if not f.is_file() or f.stat().st_size!=item['bytes']:return False
    with f.open('rb') as src:
        if len(item['digest'])==40:
            digest = hashlib.sha1(('blob '+str(item['bytes'])+'\0').encode()+src.read()).hexdigest()
        else:
            h=hashlib.sha256()
            for data in iter(lambda:src.read(1<<22),b''):h.update(data)
            digest=h.hexdigest()
    return digest==item['digest']
def fetch(name):
    dest = root/name
    item=PINS['files'][name]
    if dest.exists():
        if not check(dest,item):raise ValueError('wrong file '+name)
        return
    tmp=dest.with_suffix(dest.suffix+'.partial')
    url='https://huggingface.co/{repo}/resolve/{rev}/'.format(**PINS)+name
    subprocess.run(['curl','-q','-fsSL','--retry','3','--retry-delay','2','--proto','=https','--proto-redir','=https','--max-time','1800','--max-filesize',str(max(4096,item['bytes'])),'-o',tmp,url],check=True)
    if not check(tmp,item):raise ValueError(name)
    os.replace(tmp,dest)
    print('Verified',name,flush=True)
if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--assistant':
        PINS=json.loads(Path(__file__).with_name('draft_pins.json').read_text())
    elif len(sys.argv)!=2 or sys.argv[1]=='--assistant':
        sys.exit('usage: python fetch.py [--assistant] DESTINATION')
    root=Path(sys.argv[-1])
    root.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(4) as p:list(p.map(fetch, sorted(PINS['files'],key=lambda n:PINS['files'][n]['bytes'])))
