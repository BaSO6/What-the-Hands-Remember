#!/usr/bin/env python3
"""Resolve EGL device associated with CUDA-visible logical GPU 0 (physical GPU1).

No context is created. Refuse unknown mappings rather than accidentally render on GPU0.
Based on NVIDIA EGL_CUDA_DEVICE_NV device attribute (0x323A).
"""
import ctypes,ctypes.util,os,sys,subprocess,pathlib
if os.environ.get('CUDA_VISIBLE_DEVICES')!='1':
    raise SystemExit('V19_EGL_PROBE_REQUIRES_CUDA_VISIBLE_DEVICES=1')
libname=ctypes.util.find_library('EGL') or 'libEGL.so.1'
lib=ctypes.CDLL(libname)
lib.eglGetProcAddress.restype=ctypes.c_void_p
lib.eglGetProcAddress.argtypes=[ctypes.c_char_p]
query=lib.eglGetProcAddress(b'eglQueryDevicesEXT')
attr=lib.eglGetProcAddress(b'eglQueryDeviceAttribEXT')
if not query or not attr:raise SystemExit('V19_EGL_MAPPING_UNAVAILABLE: missing EGL extensions')
q=ctypes.CFUNCTYPE(ctypes.c_uint,ctypes.c_int,ctypes.POINTER(ctypes.c_void_p),ctypes.POINTER(ctypes.c_int))(query)
a=ctypes.CFUNCTYPE(ctypes.c_uint,ctypes.c_void_p,ctypes.c_int,ctypes.POINTER(ctypes.c_ssize_t))(attr)
arr=(ctypes.c_void_p*16)();num=ctypes.c_int(0)
if not q(16,arr,ctypes.byref(num)) or num.value<1:
    raise SystemExit('V19_EGL_DEVICE_ENUMERATION_FAILED')
reported=[]
for i in range(min(num.value,16)):
    cuda=ctypes.c_ssize_t(-1)
    ok=a(arr[i],0x323A,ctypes.byref(cuda))
    reported.append((i,int(cuda.value) if ok else -1))
print('V19_EGL_GPU_MAPPING',reported,flush=True)
# When the EGL driver exposes a DRM render node, independently confirm its PCI
# bus ID against physical nvidia-smi GPU1. Some drivers do not expose a node.
def normalize_bus(x):
    a=x.strip().lower().split(':')
    if len(a)==3:
        try:return f'{int(a[0],16):04x}:{int(a[1],16):02x}:{a[2]}'
        except Exception:return x.strip().lower()
    return x.strip().lower()
try:
    physical_pci=normalize_bus(subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=pci.bus_id','--format=csv,noheader'],text=True).strip().splitlines()[0])
except Exception:physical_pci=None
strptr=lib.eglGetProcAddress(b'eglQueryDeviceStringEXT')
render_pci={}
if strptr:
    qs=ctypes.CFUNCTYPE(ctypes.c_char_p,ctypes.c_void_p,ctypes.c_int)(strptr)
    for i in range(min(num.value,16)):
        node=qs(arr[i],0x3377)
        if not node:continue
        name=pathlib.Path(node.decode(errors='replace')).name
        sysfs=pathlib.Path('/sys/class/drm')/name/'device'
        if sysfs.exists():
            render_pci[i]=normalize_bus(sysfs.resolve().name)
print('V19_EGL_DRM_PCI',render_pci,'nvidia_smi_gpu1_pci',physical_pci,flush=True)
# NVIDIA extension returns the CUDA runtime index; with a single visible GPU
# that must be cuda:0. Unknown (-1) or ambiguous mappings are NOT accepted.
selected=[i for i,d in reported if d==0]
if physical_pci is not None and render_pci:
    pci_matches=[i for i,bus in render_pci.items() if bus==physical_pci]
    if len(pci_matches)==1:
        if selected and selected!=pci_matches:
            raise SystemExit('V19_EGL_CUDA_AND_PCI_DISAGREE; refusing wrong GPU '+repr((selected,pci_matches)))
        selected=pci_matches
    elif selected and selected[0] in render_pci:
        raise SystemExit('V19_EGL_SELECTED_PCI_DOES_NOT_MATCH_GPU1; refusing '+repr((selected,render_pci,physical_pci)))
if len(selected)!=1:
    raise SystemExit('V19_CANNOT_PROVE_EGL_IS_GPU1; set up EGL mapping before launch '+repr(reported))
print('V19_EGL_INDEX_FOR_PHYSICAL_GPU1',selected[0],flush=True)
if len(sys.argv)>1:
    with open(sys.argv[1],'w') as f:f.write(str(selected[0])+'\n')
