#!/usr/bin/env python3
"""Strict preflight for CPU OSMesa + CUDA physical GPU 1 (no EGL context)."""
import ctypes,ctypes.util,os,subprocess
if os.environ.get('CUDA_VISIBLE_DEVICES')!='1':
    raise SystemExit('GPU_ISOLATION_FAIL: CUDA_VISIBLE_DEVICES must be exactly 1')
if os.environ.get('CUDA_DEVICE_ORDER')!='PCI_BUS_ID':
    raise SystemExit('GPU_ISOLATION_FAIL: CUDA_DEVICE_ORDER must be PCI_BUS_ID')
if os.environ.get('PYOPENGL_PLATFORM')!='osmesa' or os.environ.get('MUJOCO_GL')!='osmesa':
    raise SystemExit('SOFTWARE_RENDER_FAIL: OSMesa environment missing')

def norm(s):
    return s.strip().lower().replace('00000000:','0000:')

# Check the actual CUDA Driver API enumeration, not merely the environment mask.
try:
    cuda=ctypes.CDLL('libcuda.so.1')
    cuda.cuInit.argtypes=[ctypes.c_uint];cuda.cuInit.restype=ctypes.c_int
    cuda.cuDeviceGetCount.argtypes=[ctypes.POINTER(ctypes.c_int)];cuda.cuDeviceGetCount.restype=ctypes.c_int
    cuda.cuDeviceGet.argtypes=[ctypes.POINTER(ctypes.c_int),ctypes.c_int];cuda.cuDeviceGet.restype=ctypes.c_int
    cuda.cuDeviceGetPCIBusId.argtypes=[ctypes.c_char_p,ctypes.c_int,ctypes.c_int];cuda.cuDeviceGetPCIBusId.restype=ctypes.c_int
    if cuda.cuInit(0)!=0:raise RuntimeError('cuInit failed')
    n=ctypes.c_int()
    if cuda.cuDeviceGetCount(ctypes.byref(n))!=0 or n.value!=1:
        raise RuntimeError('CUDA logical device count is not 1: '+str(n.value))
    dev=ctypes.c_int()
    if cuda.cuDeviceGet(ctypes.byref(dev),0)!=0:raise RuntimeError('cuDeviceGet(0) failed')
    bus=ctypes.create_string_buffer(32)
    if cuda.cuDeviceGetPCIBusId(bus,len(bus),dev.value)!=0:raise RuntimeError('cuDeviceGetPCIBusId failed')
    actual=norm(bus.value.decode())
    expected=norm(subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=pci.bus_id','--format=csv,noheader'],text=True).strip().splitlines()[0])
    if actual!=expected:raise RuntimeError('GPU1 physical PCI mismatch CUDA='+actual+' NVIDIA-SMI='+expected)
    print('V19_CUDA_LOGICAL0_EQUALS_NVIDIA_SMI_GPU1',actual,flush=True)
except Exception as e:
    raise SystemExit('V19_CANNOT_PROVE_CUDA_GPU1: '+repr(e))

# Use OSMesa's own GL implementation; reject GPU renderer drivers explicitly.
try:
    name=ctypes.util.find_library('OSMesa') or 'libOSMesa.so.8'
    lib=ctypes.CDLL(name)
    lib.OSMesaCreateContextExt.restype=ctypes.c_void_p
    lib.OSMesaCreateContextExt.argtypes=[ctypes.c_uint,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
    lib.OSMesaMakeCurrent.restype=ctypes.c_uint
    lib.OSMesaMakeCurrent.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_uint,ctypes.c_int,ctypes.c_int]
    lib.OSMesaDestroyContext.argtypes=[ctypes.c_void_p]
    lib.glGetString.restype=ctypes.c_char_p
    lib.glGetString.argtypes=[ctypes.c_uint]
    ctx=lib.OSMesaCreateContextExt(0x1908,16,0,0,None) # GL_RGBA
    if not ctx:raise RuntimeError('OSMesaCreateContextExt failed')
    try:
        buf=ctypes.create_string_buffer(16*16*4)
        if not lib.OSMesaMakeCurrent(ctx,ctypes.cast(buf,ctypes.c_void_p),0x1401,16,16):
            raise RuntimeError('OSMesaMakeCurrent failed')
        vendor=(lib.glGetString(0x1F00) or b'').decode(errors='replace')
        renderer=(lib.glGetString(0x1F01) or b'').decode(errors='replace')
        if not vendor or not renderer:raise RuntimeError('OSMesa GL vendor/renderer unavailable')
        if 'nvidia' in vendor.lower() or 'nvidia' in renderer.lower():
            raise RuntimeError('Unexpected NVIDIA renderer, refusing alleged CPU fallback')
        print('V19_OSMESA_CPU_RENDER_VERIFIED',{'vendor':vendor,'renderer':renderer},flush=True)
    finally:lib.OSMesaDestroyContext(ctx)
except Exception as e:
    raise SystemExit('V19_OSMESA_NOT_PROVEN: '+repr(e))

try:
    from OpenGL import osmesa,GL
    print('V19_PYOPENGL_OSMESA_IMPORT_OK',flush=True)
except Exception as e:
    raise SystemExit('V19_PYOPENGL_OSMESA_UNAVAILABLE: '+repr(e))

print('V19_SAFE_RENDER_PREFLIGHT_OK',flush=True)
