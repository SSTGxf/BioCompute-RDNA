"""Experimental CPU-tensor PyTorch bridge to Vulkan FP32 linear operators.

Not a torch device backend. CPU attention, embeddings, normalization, loss
and optimizer remain unchanged. Native sessions are serialized and bounded.
"""
import ctypes as C
import os
from collections import OrderedDict
from threading import RLock
from pathlib import Path

P = C.POINTER(C.c_float)


class Backend:
    def __init__(self, library, shaders, device=0, max_sessions=2):
        if not 1 <= max_sessions <= 4:
            raise ValueError("max_sessions must be 1..4")
        self.lib = C.CDLL(str(Path(library).resolve()))
        self.shaders = os.fsencode(Path(shaders).resolve())
        self.device = int(device)
        if not 0 <= self.device <= 1024:
            raise ValueError("Invalid device")
        self.max_sessions = max_sessions
        self.sessions = OrderedDict()
        self.lock = RLock()
        self.closed = False
        self.lib.bc_error.argtypes = []
        self.lib.bc_error.restype = C.c_char_p
        self.lib.bc_create.argtypes = [C.c_uint32]*4 + [C.c_char_p]
        self.lib.bc_create.restype = C.c_void_p
        self.lib.bc_destroy.argtypes = [C.c_void_p]
        self.lib.bc_destroy.restype = None
        self.lib.bc_forward.argtypes = [C.c_void_p] + [P]*4
        self.lib.bc_forward.restype = C.c_int
        self.lib.bc_backward.argtypes = [C.c_void_p] + [P]*6
        self.lib.bc_backward.restype = C.c_int

    def _error(self):
        return RuntimeError("BioCompute: " + self.lib.bc_error().decode(errors="replace"))

    def _session(self, m, n, k):
        if self.closed:
            raise RuntimeError("Backend is closed")
        if min(m,n,k)<1 or max(m,n,k)>8192 or max(m*k,n*k,m*n)>16*1024*1024:
            raise ValueError("Shape outside experimental backend limits")
        key = (m,n,k)
        if key not in self.sessions:
            if len(self.sessions) >= self.max_sessions:
                _, old = self.sessions.popitem(last=False)
                self.lib.bc_destroy(old)
            ctx = self.lib.bc_create(m,n,k,self.device,self.shaders)
            if not ctx:
                raise self._error()
            self.sessions[key] = ctx
        self.sessions.move_to_end(key)
        return self.sessions[key]

    @staticmethod
    def _ptr(t):
        return None if t is None else C.cast(t.data_ptr(),P)

    @staticmethod
    def _check(*tensors):
        import torch
        for t in tensors:
            if t is not None and (not isinstance(t,torch.Tensor) or t.device.type!="cpu" or
                                  t.dtype!=torch.float32 or not t.is_contiguous()):
                raise ValueError("Expected contiguous CPU FP32 tensor")

    def forward(self, x, w, bias):
        import torch
        self._check(x,w,bias)
        if x.ndim!=2 or w.ndim!=2 or x.shape[1]!=w.shape[1] or (bias is not None and bias.shape!=(w.shape[0],)):
            raise ValueError("Invalid linear shape")
        m,k = x.shape
        n = w.shape[0]
        out = torch.empty((m,n),dtype=torch.float32,device="cpu")
        with self.lock:
            ctx = self._session(m,n,k)
            if self.lib.bc_forward(ctx,self._ptr(x),self._ptr(w),self._ptr(bias),self._ptr(out)):
                raise self._error()
        return out

    def backward(self, x, w, grad, has_bias):
        import torch
        self._check(x,w,grad)
        if x.ndim!=2 or w.ndim!=2 or x.shape[1]!=w.shape[1] or grad.shape!=(x.shape[0],w.shape[0]):
            raise ValueError("Invalid gradient shape")
        m,k=x.shape
        n=w.shape[0]
        dx,dw=torch.empty_like(x),torch.empty_like(w)
        db=torch.empty(n,dtype=torch.float32,device="cpu") if has_bias else None
        with self.lock:
            ctx=self._session(m,n,k)
            if self.lib.bc_backward(ctx,self._ptr(x),self._ptr(w),self._ptr(grad),
                                    self._ptr(dx),self._ptr(dw),self._ptr(db)):
                raise self._error()
        return dx,dw,db

    def close(self):
        with self.lock:
            for ctx in self.sessions.values():
                self.lib.bc_destroy(ctx)
            self.sessions.clear()
            self.closed=True

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.close()


def install_linear(model, backend, max_weight_elements=2**20):
    """Replace eligible nn.Linear children in-place, before optimizer creation.

    Keep the exact Parameter objects and state_dict keys, including tied
    embedding/output weights. Larger layers deliberately remain CPU.
    """
    import torch
    import torch.nn as nn
    from torch.autograd.function import once_differentiable

    class VulkanLinearFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight, bias):
            if any(t.device.type!="cpu" or t.dtype!=torch.float32 for t in
                   (x,weight,bias) if t is not None):
                raise ValueError("Experimental bridge accepts CPU FP32 tensors only")
            shape=x.shape
            if not shape or shape[-1]!=weight.shape[1]:
                raise ValueError("Invalid input feature dimension")
            flat=x.reshape(-1,weight.shape[1]).contiguous()
            w=weight.contiguous()
            b=None if bias is None else bias.contiguous()
            ctx.save_for_backward(x,weight)
            ctx.has_bias=bias is not None
            return backend.forward(flat,w,b).reshape(*shape[:-1],weight.shape[0])

        @staticmethod
        @once_differentiable
        def backward(ctx, grad):
            x,w=ctx.saved_tensors
            flat=x.reshape(-1,w.shape[1]).contiguous()
            dx,dw,db=backend.backward(flat,w.contiguous(),
                                      grad.reshape(-1,w.shape[0]).contiguous(),ctx.has_bias)
            return dx.reshape(x.shape),dw,db

    class VulkanLinear(nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.in_features=layer.in_features
            self.out_features=layer.out_features
            self.weight=layer.weight
            self.bias=layer.bias
            self.train(layer.training)

        def forward(self,x):
            return VulkanLinearFunction.apply(x,self.weight,self.bias)

    replaced=[]
    def visit(parent,prefix=""):
        for name,child in list(parent.named_children()):
            path=prefix+name
            if type(child) is nn.Linear and child.weight.numel()<=max_weight_elements:
                if any(t.device.type!="cpu" or t.dtype!=torch.float32
                       for t in child.parameters()):
                    raise ValueError("Install on a CPU FP32 model")
                setattr(parent,name,VulkanLinear(child))
                replaced.append(path)
            else:
                visit(child,path+".")
    visit(model)
    return replaced
