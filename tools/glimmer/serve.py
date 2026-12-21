"""Single-user Glimmer on loopback. Greedy decoding and local digest logs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import select
import signal
import struct
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from jinja2 import TemplateError
from openchat import Template, Answer, PINS

NAME="glimmer-1.5"
ROOT=Path(__file__).resolve().parent
def digest(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}i",*ids)).hexdigest()

def compact(obj):
    return json.dumps(obj,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()

class Runtime:
    def __init__(self,args):
        self.args=args
        self.lock=threading.Lock()
        self.template=Template(args.model)
        self.worker=None
        self.pins=dict(target=json.loads(PINS.read_bytes())["rev"],
                       assistant=json.loads((ROOT/"draft_pins.json").read_bytes())["rev"],
                       build=hashlib.sha256(args.worker.read_bytes()).hexdigest(),
                       arithmetic="a8",cache="local-bf16/global-q4",context=args.ctx)
        self.args.log.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        self.log=open(self.args.log,'a',buffering=1)
        self.pins['frontend']=hashlib.sha256(b''.join((ROOT/f).read_bytes() for f in ['serve.py','openchat.py','chat/chat.py'])).hexdigest()

    def start(self):
        c=self.args
        cmd=[str(c.worker),str(c.model),str(c.assistant),str(c.ctx)]
        if c.guard:
            cmd=['python3','-B',str(c.guard),str(c.log.parent),*cmd]
        self.worker=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        if self.worker.stdout.readline().strip()!='ready':
            raise RuntimeError("CUDA worker startup failed. Check guard and model paths.")

    def stop(self):
        if self.worker:
            self.worker.stdin.close()
            try:self.worker.wait(timeout=4)
            except subprocess.TimeoutExpired:
                self.worker.terminate()
                self.worker.wait(timeout=8)
        self.log.close()

    def generate(self,ids,limit,client,emit,receipt,ordinary=False,cold=False):
        proc=self.worker
        if proc.poll() is not None:
            raise RuntimeError("worker stopped")
        line=f"{limit} {int(ordinary)} {int(cold)} "+' '.join(map(str,ids))+'\n'
        proc.stdin.write(line)
        proc.stdin.flush()
        generated=[]
        failure=None
        while True:
            row=proc.stdout.readline().split()
            if not row:
                raise RuntimeError("worker exited")
            if row[0]=='cancel':
                raise failure or ConnectionAbortedError()
            if row[0]=='done':
                if failure:
                    raise failure
                _,used,pp,dec,rounds,hits,tried,issued,draft,verify,logits,output=row
                if output!=digest(generated):
                    raise RuntimeError("worker output mismatch")
                new=len(ids)-int(used)
                receipt.update(cached=int(used),new=new,prefill_s=float(pp),decode_s=float(dec),
                     prefill_tps=round(new/float(pp),2) if new else None,
                     decode_tps=round((len(generated)-1)/float(dec),2) if len(generated)>1 else None,
                     rounds=int(rounds),accepted=int(hits),tried=int(tried),issued=int(issued),
                     draft_s=float(draft),verify_s=float(verify),logits_sha=logits,
                     output_sha=output,generated=len(generated))
                return
            if failure:continue
            try:
                if client is not None and select.select([client],[],[],0)[0]:
                    raise ConnectionAbortedError()
                if row[0] in ("progress","top"):continue
                if row[0]!="ids":raise RuntimeError("bad response from worker")
                batch=list(map(int,row[1:]))
                generated.extend(batch)
                emit(batch)
            except Exception as e:
                # Drain the end marker even if a client left during streaming.
                failure=e
                proc.stdin.write('!\n')
                proc.stdin.flush()

class API(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def setup(self):
        super().setup()
        self.connection.settimeout(90)

    def reply(self,status,obj):
        raw=compact(obj)
        self.send_response(status)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def handle(self):
        try:super().handle()
        except (BrokenPipeError,ConnectionResetError,TimeoutError):pass

    def do_GET(self):
        if self.path=='/v1/models':
            ok=self.server.runtime.worker.poll() is None
            self.reply(200 if ok else 503,dict(object='list',data=[dict(id=NAME,object='model',owned_by='local')] if ok else []))
        else:self.send_error(404)

    def do_POST(self):
        rt=self.server.runtime
        if self.path!='/v1/chat/completions':
            return self.send_error(404)
        if self.headers.get("Origin") or self.headers.get_content_type()!="application/json":
            return self.send_error(403)
        reqid='chatcmpl-'+uuid.uuid4().hex
        start=time.monotonic()
        sent=False
        record=None
        try:
            n=int(self.headers.get('Content-Length',0))
            if not 0<n<=8*1024**2:raise ValueError("request length")
            r=json.loads(self.rfile.read(n))
            if not isinstance(r,dict):raise ValueError('expected object')
            if r.get("model")!=NAME or r.get("n",1)!=1 or r.get("stop"):
                raise ValueError("unsupported model, multiple answers or stop strings")
            if (r.get('response_format') or {}).get('type','text')!='text':
                raise ValueError("text only")
            effort=r.get("reasoning_effort") or rt.args.effort
            if effort not in ("low","medium","high","xhigh"):raise ValueError("reasoning effort")
            ids,schemas=rt.template.prompt(r,effort)
            room=rt.args.ctx-len(ids)
            limit=min(room,int(r.get('max_completion_tokens') or r.get('max_tokens') or 8192))
            if limit<1:raise ValueError("no generation space")
            stream=r.get("stream",False)
            head=dict(id=reqid,model=NAME,created=int(time.time()))
            answer=Answer(rt.template.tok,schemas)
            def event(delta,finish=None,usage=None):
                obj=dict(**head,object="chat.completion.chunk",choices=[
                    dict(index=0,delta=delta,finish_reason=finish)])
                if usage:obj["usage"]=usage
                self.wfile.write(b"data: "+compact(obj)+b"\n\n")
            def on_batch(batch):
                text=''.join(filter(None,(answer.push(t) for t in batch)))
                if text and stream:event(dict(content=text))
            with rt.lock:
                if select.select([self.connection],[],[],0)[0]:return
                record=dict(**rt.pins,id=reqid,at=int(time.time()),input=len(ids),
                        prompt_sha=digest(ids),effort=effort,limit=limit,mode="greedy",
                        stream=bool(stream),queue_s=round(time.monotonic()-start,6))
                if stream:
                    self.send_response(200)
                    self.send_header('Content-Type','text/event-stream; charset=utf-8')
                    self.send_header('Cache-Control','no-cache')
                    self.end_headers()
                    sent=True
                    event(dict(role='assistant'))
                rt.generate(ids,limit,self.connection,on_batch,record)
                if rt.args.audit:
                    check={}
                    rt.generate(ids,limit,None,lambda x:None,check,True,True)
                    record['audit']=all(check[k]==record[k] for k in ('logits_sha','output_sha','generated'))
                    if not record['audit']:raise RuntimeError('replay failed')
                calls=[]
                if answer.finished:
                    calls=[dict(id='call_'+reqid[9:25]+'_'+str(i),type='function',function=f)
                           for i,f in enumerate(answer.calls)]
                finish="length" if not answer.finished else "tool_calls" if calls else "stop"
                usage=dict(prompt_tokens=len(ids),completion_tokens=record['generated'],
                           total_tokens=len(ids)+record['generated'],
                           prompt_tokens_details=dict(cached_tokens=record["cached"]))
                if stream:
                    if calls:event(dict(tool_calls=[dict(index=i,**c) for i,c in enumerate(calls)]))
                    event({},finish,usage)
                    self.wfile.write(b'data: [DONE]\n\n')
                else:
                    msg=dict(role='assistant',content=''.join(answer.text) or None)
                    if calls:msg['tool_calls']=calls
                    self.reply(200,dict(**head,object='chat.completion',usage=usage,
                        choices=[dict(index=0,message=msg,finish_reason=finish)]))
                record.update(finish=finish,tools=len(calls))
        except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError,TimeoutError):
            if record:record['finish']='cancelled'
        except Exception as e:
            if record:record['finish']='error'
            # Never log request text, generated reasoning or tool arguments.
            print('request failed',reqid,type(e).__name__,flush=True)
            error=dict(error=dict(message='Glimmer could not complete the request. Check the local console.',
                                  type='invalid_request_error',code='glimmer_error'))
            if sent:self.wfile.write(b'data: '+compact(error)+b'\n\ndata: [DONE]\n\n')
            else:self.reply(400 if isinstance(e,(KeyError,TypeError,AttributeError,ValueError,TemplateError)) else 500,error)
        finally:
            if record:
                record['elapsed_s']=round(time.monotonic()-start,6)
                rt.log.write(json.dumps(record)+'\n')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('model','assistant','log'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--worker',type=Path,default=ROOT/'build/worker')
    p.add_argument('--guard',type=Path)
    p.add_argument('--ctx',type=int,choices=[8192,32768,65536,131072],default=65536)
    p.add_argument('--effort',choices=['low','medium','high','xhigh'],default='medium')
    p.add_argument('--port',type=int,default=11436)
    p.add_argument('--audit',action='store_true',help='also run a cold ordinary control for every answer')
    args=p.parse_args()
    os.umask(0o077)
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(0))
    with ThreadingHTTPServer(('127.0.0.1',args.port),API) as http:
        http.runtime=Runtime(args)
        try:
            http.runtime.start()
            print(f"Ready. http://127.0.0.1:{args.port}/v1   {NAME}   ctx {args.ctx}",flush=True)
            http.timeout=0.5
            while http.runtime.worker.poll() is None:
                http.handle_request()
            raise SystemExit("Glimmer stopped. Check the memory guard before restarting.")
        except KeyboardInterrupt:pass
        finally:http.runtime.stop()
if __name__=='__main__':
    main()
