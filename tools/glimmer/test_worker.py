"""Test the resident CUDA worker on a short fixture and a wrapped local ring."""
from pathlib import Path
import json, sys, subprocess
from chat.chat import encode_prompt
from hashlib import sha256
from struct import pack

def check(proc,model):
    def request(ids,n,plain=0,cold=0,cancel=False):
        proc.stdin.write(f'{n} {plain} {cold} '+ ' '.join(map(str,ids))+'\n')
        proc.stdin.flush()
        out=[]
        while True:
            parts=proc.stdout.readline().split()
            assert parts, "worker exited"
            if parts[0]=="progress":continue
            if parts[0]=="cancel":
                assert cancel
                return
            if parts[0]=="done":
                print(' '.join(parts[:8]),parts[-1][:16],flush=True)
                assert sha256(pack('<%di'%len(out),*out)).hexdigest()==parts[-1]
                return (out,parts[-2]),int(parts[1])
            assert parts[0]=='ids'
            out.extend(map(int,parts[1:]))
            if cancel and len(out)==1:
                proc.stdin.write('!\n')
                proc.stdin.flush()
    ids=encode_prompt(model,Path('fixtures/bus.txt').read_text().rstrip('\n'),'low',None)[1]
    assert proc.stdout.readline().strip()=='ready'
    base,used=request(ids,256)
    assert used==0 and sha256(pack('<%di'%len(base[0]),*base[0])).hexdigest()==json.loads(Path('fixtures/bus.json').read_text())['generated_sha256']
    assert request(ids,256)==(base,len(ids))
    assert request(ids,256,1,1)==(base,0)
    long=ids[:1]+[42,998]*1120+ids[1:]
    before,_=request(long,23)
    request(long,512,cancel=True)
    request(ids,5)
    assert request(long,23)==(before,len(long))
    more=long+before[0]+[200008,200022,882,200023,42,200008,200022,78191]
    pref,reused=request(more,32)
    assert reused==len(long)
    assert request(more,32,1,1)==(pref,0)
    edited=more.copy()
    edited[1024]+=1
    assert request(edited,16)[0]==request(edited,16,1,1)[0]
    print('PASS bus, cold, warm, cancel, side, wrap, append, edit',flush=True)

if __name__=='__main__':
    with subprocess.Popen(sys.argv[1:],text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        try: check(proc,Path(sys.argv[-3]))
        finally: proc.stdin.close()
        assert proc.wait()==0
