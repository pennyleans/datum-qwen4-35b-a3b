"""Fit groups of four signed bytes to the response of one real expert.
Calibration is offline. The runtime receives one scale, eight subscales
and sixty-four nine-bit table indices per 256 weights.
"""
import numpy as np
from pack10 import trial, vector_pack, vector_unpack


def encode(d,ls,ids):
    ids=np.asarray(ids)
    if d.dtype!=np.float16 or ls.dtype!=np.int8 or ids.ndim!=2 or ids.shape[1]!=64:
        raise ValueError("invalid fields")
    n=len(ids)
    if d.shape!=(n,1) or ls.shape!=(n,8) or not np.all(np.isfinite(d)) or np.any(d<0) or np.any(ls<0):
        raise ValueError("invalid scales")
    return np.concatenate([d.astype('<f2').view(np.uint8),np.zeros((n,2),np.uint8),ls.view(np.uint8),
                           vector_pack(ids,9)],axis=1)


def decode(blobs,book):
    if blobs.dtype!=np.uint8 or blobs.ndim!=2 or blobs.shape[1]!=84 or np.any(blobs[:,2:4]):
        raise ValueError("invalid block")
    if book.shape!=(512,4) or book.dtype!=np.int8 or np.any(book==-128):
        raise ValueError("invalid table")
    d=blobs[:,:2].copy().view('<f2').astype(np.float32)
    ls=blobs[:,4:12].view(np.int8)
    if not np.all(np.isfinite(d)) or np.any(d<0) or np.any(ls<0):
        raise ValueError("invalid scale")
    return (book[vector_unpack(blobs[:,12:],9)].reshape(-1,8,32)*(d*ls)[:,:,None]).reshape(-1,256)


def metric_choice(target,sc,book,G):
    # Compare squared errors under the four-column metric G.
    # The shared squared-target term cancels for each row.
    ref=book@G
    norms=(ref*book).sum(1)
    ids=np.argmin(sc[:,None]*norms-2*(target@ref.T),axis=1)
    return np.where(sc>0,ids,0)


def curvature(x,damping):
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("invalid calibration activations")
    h=x.astype(np.float64).T@x.astype(np.float64)/len(x)
    scale=h.trace()/len(h)
    if not scale>0:
        raise ValueError("empty activation signal")
    h.flat[::len(h)+1]+=scale*damping
    # Reverse Cholesky gives the upper triangular GPTQ feedback without a dense inverse.
    upper=np.linalg.cholesky(h[::-1,::-1])[::-1,::-1]
    u=np.linalg.inv(upper)
    return h.astype(np.float32),u.astype(np.float32)


def feedback(w,sc,book,u):
    # Each row-vector error e writes e inv(Uii) Uij into later groups.
    x=w.copy()
    ids=np.zeros((len(w),w.shape[1]//4),np.uint16)
    for start in range(0,w.shape[1],128):
        end=start+128
        local=x[:,start:end].copy()
        carry=np.empty_like(local)
        for off in range(0,128,4):
            k=start+off
            t=local[:,off:off+4]
            s=sc[:,k//32]
            inv=np.linalg.inv(u[k:k+4,k:k+4])
            q=metric_choice(t,s,book,inv@inv.T)
            ids[:,k//4]=q
            err=(t-s[:,None]*book[q])@inv
            carry[:,off:off+4]=err
            local[:,off+4:]-=err@u[k:k+4,k+4:end]
        if end<w.shape[1]:
            x[:,end:]-=carry@u[start:end,end:]
    return ids


def refine(w,sc,book,ids,h):
    # Coordinate descent minimizes response error while keeping stored scales fixed.
    z=book[ids].reshape(w.shape)*np.repeat(sc,32,axis=1)
    residual=(w-z)@h
    new=ids.copy()
    for start in range(0,w.shape[1],128):
        end=start+128
        delta=np.zeros_like(z[:,start:end])
        for k in range(start,end,4):
            before=z[:,k:k+4]
            s=sc[:,k//32]
            block=h[k:k+4,k:k+4]
            g=residual[:,k:k+4]+delta[:,:k-start]@h[start:k,k:k+4]
            norm=np.sum((book@block)*book,axis=1)
            idx=np.argmin(s[:,None]*norm-2*((g+before@block)@book.T),axis=1)
            new[:,k//4]=np.where(s>0,idx,0)
            delta[:,k-start:k+4-start]=before-book[idx]*s[:,None]
        if end<w.shape[1]:
            residual[:,end:]+=delta@h[start:end,end:]
    return new


def variants(w,table,h,u):
    if w.ndim!=2 or w.shape[1]%256 or not np.isfinite(w).all():
        raise ValueError("weight shape")
    d,ls,ids=trial(w.reshape(-1,32),table,fields=True)
    yield 'direct',encode(d,ls,ids)
    sc=(d.astype(np.float32)*ls).reshape(len(w),-1)
    book=table.astype(np.float32)
    ids=feedback(w,sc,book,u)
    yield 'feedback',encode(d,ls,ids.reshape(-1,64))
    ids=refine(w,sc,book,ids,h)
    yield 'polished',encode(d,ls,ids.reshape(-1,64))
