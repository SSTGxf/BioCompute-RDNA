import ctypes as C
import sys
import math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from biocompute import Backend

def arr(values):
    return (C.c_float*len(values))(*values)

def check(actual,expected):
    assert len(actual)==len(expected)
    for a,b in zip(actual,expected):
        assert math.isfinite(a) and abs(a-b)<1e-5+1e-5*abs(b),(a,b)

with Backend(sys.argv[1],sys.argv[2],max_sessions=1) as backend:
    m,n,k=3,5,7
    x=arr([((i*7)%19-9)/10 for i in range(m*k)])
    w=arr([((i*11)%23-11)/10 for i in range(n*k)])
    b=arr([i/7 for i in range(n)])
    g=arr([((i*3)%11-5)/10 for i in range(m*n)])
    y=arr([0]*(m*n));dx=arr([0]*(m*k));dw=arr([0]*(n*k));db=arr([0]*n)
    ctx=backend._session(m,n,k)
    assert backend.lib.bc_forward(ctx,x,w,b,y)==0,backend._error()
    ref=[sum(x[i*k+t]*w[j*k+t] for t in range(k))+b[j] for i in range(m) for j in range(n)]
    check(y,ref)
    assert backend.lib.bc_backward(ctx,x,w,g,dx,dw,db)==0,backend._error()
    check(dx,[sum(g[i*n+j]*w[j*k+t] for j in range(n)) for i in range(m) for t in range(k)])
    check(dw,[sum(g[i*n+j]*x[i*k+t] for i in range(m)) for j in range(n) for t in range(k)])
    check(db,[sum(g[i*n+j] for i in range(m)) for j in range(n)])
    assert backend.lib.bc_forward(ctx,x,w,None,y)==0,backend._error()
    check(y,[v-b[i%n] for i,v in enumerate(ref)])
    x[0]=float("nan")
    assert backend.lib.bc_forward(ctx,x,w,b,y)!=0
    assert "Nonfinite" in str(backend._error())
    assert backend._session(1,1,1)
    assert len(backend.sessions)==1
print("linear ABI PASS")
