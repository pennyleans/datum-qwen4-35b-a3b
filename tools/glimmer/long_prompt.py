"""One first-party retrieval and coding probe. The 128K count includes 255 forced steps."""
import argparse,hashlib,sys
from pathlib import Path
from chat.chat import encode_prompt
def create(root,n):
    pre='Read the ticket archive below. The final question specifies one ticket. Each ticket is unique.\n'
    query='\nEnd of archive. Write exactly one Python function named capacity(n) for ticket MT-7042. It must compute the least number of vehicles needed for n groups. Use the two integer values recorded for MT-7042. No prose.'
    start='<ARCHIVE>'
    tok,ids,_=encode_prompt(root,pre+start+query,'low',None)
    raw=tok.decode(ids,skip_special_tokens=False)
    assert raw.count(start)==1
    left,right=raw.split(start)
    codes=lambda x:tok.encode(x,add_special_tokens=False).ids
    # Place the requested record far from either end and outside the sliding window.
    items=[]
    for i in range(n//12+1):
        key=hashlib.sha256(('glimmer-archive/'+str(i)).encode()).digest()
        items.append(f'RT-{i+10000}: {19+key[0]%75} people per group, {4+key[1]%22} seats per vehicle.\n')
    pos=len(items)//7
    items[pos]='MT-7042: 51 people per group, 17 seats per vehicle.\n'
    def render(m):return left+''.join(items[:m])+right
    a,b=0,len(items)
    while b-a>1:
        mid=(a+b)//2
        if len(codes(render(mid)))<=n:a=mid
        else:b=mid
    assert pos<a
    text=render(a)
    needed=n-len(codes(text))
    for pad in [max(0,needed-1),needed,needed+1]:
        candidate=text.replace(right,' note'*pad+right)
        result=codes(candidate)
        if len(result)==n and tok.decode(result,skip_special_tokens=False)==candidate:break
    else:raise ValueError('token budget')
    print(f'prompt={n} records={a} target_at={len(codes(left+"".join(items[:pos])))}',file=sys.stderr)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path);p.add_argument('n',type=int)
    a=p.parse_args()
    print(*create(a.root,a.n))
