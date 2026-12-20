"""Check a saved arithmetic example with Python 3.10+. Never execute a model answer."""
import hashlib
import json
from pathlib import Path
import re
import struct

ROOT = Path(__file__).resolve().parent
PROMPT = '41c41a7ebc83c0a5f59e8a0dde0b67bfa3bf0c4cc99bc97e26734d55d1e20f97'
NAMES = ['Datum GT1','Surgical 16GB-Fit','Surgical Max']

def require(ok, why):
    if not ok:
        raise ValueError(why)

def decode(tokens, pieces):
    require(all(type(t) is int and 0 <= t < 248320 for t in tokens),'token ID')
    return b''.join(bytes.fromhex(pieces[str(t)]) for t in tokens).decode()

def check(data, minutes):
    require(type(minutes) is int and 0 <= minutes <= 10**12,'minutes')
    pieces=data['pieces']
    prompt=data['prompt_ids']
    raw=struct.pack('<%di' % len(prompt),*prompt)
    require(hashlib.sha256(raw).hexdigest()==PROMPT,'unexpected input')
    require(decode(prompt,pieces)==data['question'],'rendering changed')
    require(list(data['runs'])==NAMES,'missing comparison')
    result=[]
    for name,record in data['runs'].items():
        row=record['response']
        require(row['row']==2 and row['prompt']==PROMPT and len(prompt)==row['n'],'wrong row')
        ids=row['ids']
        require(row['budget']==64 and 0<len(ids)<64 and ids[-1]==248046,'missing stop')
        text=decode(ids[:-1],pieces)
        require(text==record['text'],'answer text changed')
        # These three answers have the same narrow form. Parse just the coefficient.
        match=re.fullmatch(r'\(n \* ([0-9]{1,3}) \+ 16\) // 18',text)
        require(match,'unknown expression')
        ticks=(int(match[1])*minutes+16)//18
        result.append((name,text,ticks))
    return (60*minutes+16)//18,result

if __name__ == '__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('minutes',nargs='?',type=int,default=1)
    args=p.parse_args()
    raw=(ROOT/'evidence.json').read_bytes()
    require(hashlib.sha256(raw).hexdigest()=='9443a6cbc7b155f9c79a0dbca31cf258c3a3dbb9298479c43a33950ee31c3df2','changed evidence')
    expected,result=check(json.loads(raw),args.minutes)
    print(f'{args.minutes} min + 16 seconds. Expected {expected} complete ticks.')
    for name,text,actual in result:
        print(f'{name:20}  {text:24}  {actual:>4}   {"OK" if actual==expected else "DIFFERS"}')
