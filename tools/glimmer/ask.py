"""Resident, text-only Datum Glimmer driver. Each line starts a fresh conversation."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess
import sys
from chat.chat import encode_prompt

def final(ids, tokenizer):
    """Accept only a complete user-directed assistant response."""
    if not ids or ids[-1] not in (200001,200008):
        raise ValueError("No complete answer before the token limit. Increase --tokens.")
    if any(x<0 or x>=202048 or x in (200001,200008) for x in ids[:-1]):
        raise ValueError("Invalid output token or early terminal")
    marker=[328,76976,200023] # to=user + message
    start=[200007,200022,140680]
    begin=None
    if ids[:3]==marker:begin=3
    else:
        for i in range(len(ids)-6):
            if ids[i:i+6]==start+marker:
                if begin is not None:raise ValueError("Multiple final answers")
                begin=i+6
    if begin is None or begin>=len(ids)-1 or any(x>=200000 for x in ids[begin:-1]):
        raise ValueError("No unambiguous text answer")
    return tokenizer.decode(ids[begin:-1],skip_special_tokens=False)

def prompts(question):
    if question is not None:
        yield question;return
    if sys.stdin.isatty():print("Datum / Glimmer    New context each line.    /quit frees the GPU.",file=sys.stderr)
    while True:
        if sys.stdin.isatty():print("› ",file=sys.stderr,end="",flush=True)
        line=sys.stdin.readline()
        if not line or line.strip()=="/quit":break
        if line.strip():yield line.rstrip('\n')

def main():
    p=ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--runtime',type=Path)
    p.add_argument('--assistant',type=Path,help='pinned DFlash-2 weights, with --runtime build/draft')
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--ctx',type=int,default=8192)
    p.add_argument('--tokens',type=int,default=1024)
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--effort',default='low',choices=['low','medium','high','xhigh'])
    p.add_argument('--arithmetic',default='a8',choices=['a8','bf16'])
    p.add_argument('--verify',action='store_true',help='run the pinned bus fixture and check its IDs')
    p.add_argument('question',nargs='?')
    args=p.parse_args()
    if args.runtime is None:
        args.runtime=Path(__file__).parent/('build/draft' if args.assistant else 'build/glimmer')
    if args.verify:
        if args.question is not None or args.arithmetic!='a8' or args.effort!='low':p.error('use the default grouped arithmetic and low effort for verification')
        args.question=(Path(__file__).parent/'fixtures/bus.txt').read_text().rstrip('\n')
    if not 1<=args.tokens<=args.ctx<=1048576 or not 1<=args.batch<=128:p.error('check context, token limit or batch size')
    cmd=[str(args.runtime.resolve()),'--model',str(args.model),'--ctx',str(args.ctx),'--tokens',str(args.tokens),
         '--batch',str(args.batch),'--arithmetic',args.arithmetic]
    if args.assistant:
        if args.batch<16 or args.ctx>131072 or args.arithmetic!='a8':
            p.error('the DFlash-2 assistant requires A8, --batch >=16 and --ctx <=131072')
        cmd.insert(1,str(args.assistant.resolve()))
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as runner:
        ok=True
        try:
            for question in prompts(args.question):
                tokenizer,ids,_=encode_prompt(args.model,question,args.effort,None)
                if 200091 in ids or 200092 in ids:
                    raise ValueError('The text prototype cannot process media placeholders.')
                if len(ids)+args.tokens-1>args.ctx:
                    raise ValueError(f'{len(ids)} input tokens. Increase --ctx or reduce --tokens.')
                runner.stdin.write((' '.join(map(str,ids))+'\n').encode());runner.stdin.flush()
                line=runner.stdout.readline()
                if not line:raise ValueError('Runtime exited without output')
                result=[int(x) for x in line.split()]
                if len(result)>args.tokens:raise ValueError('Too many output tokens')
                try:answer=final(result,tokenizer)
                except ValueError as e:
                    if args.question is not None:raise
                    print(e,file=sys.stderr);ok=False;continue
                if args.verify:
                    import hashlib,struct,json
                    receipt=json.loads((Path(__file__).parent/'fixtures/bus.json').read_text())
                    for name,data in [('prompt',ids),('generated',result)]:
                        digest=hashlib.sha256(struct.pack(f'<{len(data)}I',*data)).hexdigest()
                        if digest!=receipt[name+'_sha256']:raise ValueError(name+' token mismatch')
                    print(f'PASS   {len(ids)} input IDs   {len(result)} generated IDs   natural stop',file=sys.stderr)
                print(answer,flush=True)
        finally:
            runner.stdin.close()
        status=runner.wait()
        return status if status else int(not ok)
if __name__=='__main__':
    try:sys.exit(main())
    except (ValueError,OSError) as exc:sys.exit('glimmer: '+str(exc))
