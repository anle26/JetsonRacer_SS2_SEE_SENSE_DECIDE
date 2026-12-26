# -*- coding: utf-8 -*-
"""Runtime TensorRT FP16 da luong cho Jetson Nano (JetPack 4.5.1 / TRT 7.1.3 / Python 3.6).

Ho tro zero-install tren Jetson Nano:
  - Tu dong dung `pycuda` neu co, hoac goi truc tiep `libcuda.so` Driver API qua ctypes
    (giong 100% pycuda, an toan da luong, KHONG bi loi output toan 0).
  - Tu dong goi `trtexec --fp16` build file `.engine` tu `.onnx` (co du phong 128MB)
    neu chua co engine hoac engine copy tu xe khac khong qua bai self-test.
"""

from __future__ import print_function

import ctypes
import ctypes.util
import gc
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import zipfile

import numpy as np

# Khoa GPU chung cho Model 1 (Lane) va Model 2 (SEE) tren 1 GPU cua Jetson Nano
SHARED_TRT_GPU_LOCK = threading.Lock()
PREBUILT_ENGINE_ZIP_JP451 = 'trt_engines_jp451.zip'
PREBUILT_ENGINE_ZIP_JP46 = 'trt_engines_jp46.zip'
DEFAULT_PREBUILT_ENGINE_ZIP = PREBUILT_ENGINE_ZIP_JP451


def get_tensorrt_version():
    """Tra ve chuoi phien ban TensorRT dang cai (vd '7.1.3.0', '8.2.1.8') hoac ''."""
    try:
        import tensorrt as trt
        return str(getattr(trt, '__version__', '') or '')
    except Exception:
        return ''


def _trt_major_minor(ver_str):
    parts = [p for p in str(ver_str or '').strip().split('.') if p]
    if len(parts) >= 2:
        return (parts[0], parts[1])
    if len(parts) == 1:
        return (parts[0], '')
    return None


def default_prebuilt_engine_zip(trt_version=None):
    """Chon ten file zip prebuilt theo phien ban TensorRT (TRT 8.x -> jp46, TRT 7.x -> jp451)."""
    ver = get_tensorrt_version() if trt_version is None else str(trt_version or '')
    mm = _trt_major_minor(ver)
    if mm is not None and mm[0] == '8':
        return PREBUILT_ENGINE_ZIP_JP46
    return PREBUILT_ENGINE_ZIP_JP451

_TRTEXEC_CANDIDATES = (
    '/usr/src/tensorrt/bin/trtexec',
    'trtexec',
)
_LIBCUDA_CANDIDATES = (
    '/usr/lib/aarch64-linux-gnu/tegra/libcuda.so.1',
    '/usr/lib/aarch64-linux-gnu/tegra/libcuda.so',
    '/usr/lib/aarch64-linux-gnu/libcuda.so.1',
    '/usr/lib/aarch64-linux-gnu/libcuda.so',
    'libcuda.so.1',
    'libcuda.so',
)
_CUDART_CANDIDATES = (
    '/usr/local/cuda/lib64/libcudart.so',
    '/usr/local/cuda-10.2/lib64/libcudart.so',
    'libcudart.so',
    'libcudart.so.10.2',
)


def find_trtexec():
    for path in _TRTEXEC_CANDIDATES:
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    return None


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        while True:
            chunk = fh.read(1 << 16)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def find_prebuilt_engine_archive(engine_path, archive_path=None, trt_version=None):
    """Tim file zip chua TensorRT .engine build san khop ban JetPack (jp46 cho TRT 8.x, jp451 cho TRT 7.x)."""
    cands = []
    if archive_path:
        cands.append(archive_path)
    ver = get_tensorrt_version() if trt_version is None else str(trt_version or '')
    preferred = default_prebuilt_engine_zip(ver)
    zip_names = [preferred]
    if not ver:
        for alt in (PREBUILT_ENGINE_ZIP_JP46, PREBUILT_ENGINE_ZIP_JP451):
            if alt not in zip_names:
                zip_names.append(alt)
    eng_dir = os.path.dirname(os.path.abspath(engine_path))
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    for zname in zip_names:
        if eng_dir:
            cands.append(os.path.join(eng_dir, zname))
        cands.append(os.path.join(repo_root, 'models', zname))
    for p in cands:
        if p and os.path.isfile(p) and os.path.getsize(p) > 0:
            return p
    return None


def extract_prebuilt_trt_engine(engine_path, onnx_path=None, archive_path=None, trt_version=None):
    """Tu dong giai nen file .engine tu zip prebuilt (`jp46` hoac `jp451`) neu khop ONNX & TensorRT."""
    ver = get_tensorrt_version() if trt_version is None else str(trt_version or '')
    zpath = find_prebuilt_engine_archive(engine_path, archive_path=archive_path, trt_version=ver)
    if not zpath:
        return False
    target_name = os.path.basename(engine_path)
    try:
        with zipfile.ZipFile(zpath, 'r') as zf:
            names = zf.namelist()
            member = None
            for nm in names:
                if os.path.basename(nm) == target_name and not nm.endswith('/'):
                    member = nm
                    break
            if member is None:
                return False

            manifest = None
            for nm in names:
                if os.path.basename(nm) == 'manifest.json':
                    try:
                        manifest = json.loads(zf.read(nm).decode('utf-8'))
                    except Exception:
                        manifest = None
                    break

            if manifest and ver:
                z_ver = str(manifest.get('tensorrt_version') or '')
                if z_ver and _trt_major_minor(z_ver) != _trt_major_minor(ver):
                    print('[TRT] Bo qua prebuilt %s trong %s vi khac TensorRT (zip=%s != may=%s) -> se build lai.'
                          % (target_name, os.path.basename(zpath), z_ver, ver))
                    sys.stdout.flush()
                    return False

            if manifest and onnx_path and os.path.isfile(onnx_path):
                eng_meta = (manifest.get('engines') or {}).get(target_name) or {}
                exp_sha = eng_meta.get('onnx_sha256')
                if exp_sha:
                    cur_sha = _sha256_file(onnx_path)
                    if cur_sha != exp_sha:
                        print('[TRT] Bo qua prebuilt %s trong %s vi ONNX da thay doi -> se build lai.'
                              % (target_name, os.path.basename(zpath)))
                        sys.stdout.flush()
                        return False

            out_dir = os.path.dirname(os.path.abspath(engine_path))
            if out_dir and not os.path.isdir(out_dir):
                os.makedirs(out_dir)
            tmp_path = engine_path + '.tmp'
            with zf.open(member, 'r') as src, open(tmp_path, 'wb') as dst:
                while True:
                    buf = src.read(1 << 16)
                    if not buf:
                        break
                    dst.write(buf)
            if os.path.getsize(tmp_path) <= 0:
                os.remove(tmp_path)
                return False
            os.replace(tmp_path, engine_path)
            kb = os.path.getsize(engine_path) / 1024.0
            print('[TRT] Da giai nen prebuilt %s (%.1f KB) tu %s — KHONG can cho build!'
                  % (engine_path, kb, os.path.basename(zpath)))
            sys.stdout.flush()
            return True
    except Exception as exc:
        print('[TRT] Khong giai nen duoc prebuilt tu %s (%s).' % (zpath, exc))
        sys.stdout.flush()
        return False


def pack_prebuilt_trt_engines(engine_paths, archive_path, onnx_map=None):
    """Dong goi cac file .engine da build tren Jetson Nano + manifest.json vao 1 file .zip de dua len Git."""
    onnx_map = onnx_map or {}
    trt_ver = ''
    try:
        import tensorrt as trt
        trt_ver = str(getattr(trt, '__version__', ''))
    except Exception:
        pass

    manifest = {
        'format': 'jetson_nano_trt_prebuilt_v1',
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'tensorrt_version': trt_ver,
        'engines': {},
    }
    packed = []
    out_dir = os.path.dirname(os.path.abspath(archive_path))
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    tmp_zip = archive_path + '.tmp'
    try:
        with zipfile.ZipFile(tmp_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
            for ep in engine_paths:
                if not (ep and os.path.isfile(ep) and os.path.getsize(ep) > 0):
                    continue
                bn = os.path.basename(ep)
                zf.write(ep, arcname=bn)
                op = onnx_map.get(ep) or onnx_map.get(bn) or (os.path.splitext(ep)[0] + '.onnx')
                meta = {'size_bytes': int(os.path.getsize(ep))}
                if op and os.path.isfile(op):
                    meta['onnx_name'] = os.path.basename(op)
                    meta['onnx_sha256'] = _sha256_file(op)
                manifest['engines'][bn] = meta
                packed.append(bn)
            if not packed:
                raise IOError('Khong tim thay file .engine nao de dong goi!')
            zf.writestr('manifest.json', json.dumps(manifest, indent=2, sort_keys=True) + '\n')
        os.replace(tmp_zip, archive_path)
    except BaseException:
        try:
            if os.path.isfile(tmp_zip):
                os.remove(tmp_zip)
        except Exception:
            pass
        raise
    return packed, int(os.path.getsize(archive_path))


def auto_build_trt_engine(onnx_path, engine_path, workspace_mb=256):
    """Tu dong build file .engine FP16 tu .onnx bang trtexec co san tren Jetson."""
    trtexec = find_trtexec()
    if not trtexec or not os.path.isfile(onnx_path):
        return False
    out_dir = os.path.dirname(os.path.abspath(engine_path))
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    tmp_path = engine_path + '.tmp'
    ws_list = [int(workspace_mb)]
    if int(workspace_mb) > 128:
        ws_list.append(128)
    last_tail = ''
    for ws in ws_list:
        cmd = [
            trtexec,
            '--onnx=%s' % onnx_path,
            '--fp16',
            '--workspace=%d' % ws,
            '--saveEngine=%s' % tmp_path,
        ]
        print('[TRT] Dang build FP16 %s tu %s (workspace=%dMB, doi ~1-2 phut)...'
              % (engine_path, onnx_path, ws))
        sys.stdout.flush()
        t0 = time.time()
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            out_bytes, _ = proc.communicate()
            rc = proc.returncode
        except Exception as exc:
            print('[TRT] Loi goi trtexec: %s' % exc)
            sys.stdout.flush()
            return False
        dt = time.time() - t0
        if rc == 0 and os.path.isfile(tmp_path) and os.path.getsize(tmp_path) > 0:
            os.replace(tmp_path, engine_path)
            kb = os.path.getsize(engine_path) / 1024.0
            print('[TRT] Build xong %s (%.1f KB trong %.1fs)' % (engine_path, kb, dt))
            sys.stdout.flush()
            return True
        try:
            if os.path.isfile(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass
        text = out_bytes.decode('utf-8', 'replace') if out_bytes else ''
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        last_tail = '\n  '.join(lines[-12:])
        print('[TRT] trtexec that bai (rc=%d, workspace=%dMB sau %.1fs)' % (rc, ws, dt))
        sys.stdout.flush()
    if last_tail:
        print('[TRT] Chi tiet loi trtexec:\n  ' + last_tail)
        sys.stdout.flush()
    return False


class _CudaDriverRuntime(object):
    """Boc CUDA Driver C API (`libcuda.so`) qua ctypes (khong can pycuda)."""

    def __init__(self, lib=None):
        if lib is None:
            lib = self._load_lib()
        self._lib = lib
        self._cuInit = self._sym('cuInit')
        self._cuDeviceGet = self._sym('cuDeviceGet')
        self._cuPrimaryCtxRetain = self._sym('cuDevicePrimaryCtxRetain')
        self._cuPrimaryCtxRelease = self._sym('cuDevicePrimaryCtxRelease_v2', 'cuDevicePrimaryCtxRelease')
        self._cuCtxPush = self._sym('cuCtxPushCurrent_v2', 'cuCtxPushCurrent')
        self._cuCtxPop = self._sym('cuCtxPopCurrent_v2', 'cuCtxPopCurrent')
        self._cuMemAlloc = self._sym('cuMemAlloc_v2', 'cuMemAlloc')
        self._cuMemFree = self._sym('cuMemFree_v2', 'cuMemFree')
        self._cuStreamCreate = self._sym('cuStreamCreate')
        self._cuStreamDestroy = self._sym('cuStreamDestroy_v2', 'cuStreamDestroy')
        self._cuStreamSync = self._sym('cuStreamSynchronize')
        self._cuMemcpyHtoDAsync = self._sym('cuMemcpyHtoDAsync_v2', 'cuMemcpyHtoDAsync')
        self._cuMemcpyDtoHAsync = self._sym('cuMemcpyDtoHAsync_v2', 'cuMemcpyDtoHAsync')

        self._cuInit.argtypes = [ctypes.c_uint]
        self._cuInit.restype = ctypes.c_int
        self._cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        self._cuDeviceGet.restype = ctypes.c_int
        self._cuPrimaryCtxRetain.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
        self._cuPrimaryCtxRetain.restype = ctypes.c_int
        self._cuPrimaryCtxRelease.argtypes = [ctypes.c_int]
        self._cuPrimaryCtxRelease.restype = ctypes.c_int
        self._cuCtxPush.argtypes = [ctypes.c_void_p]
        self._cuCtxPush.restype = ctypes.c_int
        self._cuCtxPop.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self._cuCtxPop.restype = ctypes.c_int
        self._cuMemAlloc.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        self._cuMemAlloc.restype = ctypes.c_int
        self._cuMemFree.argtypes = [ctypes.c_uint64]
        self._cuMemFree.restype = ctypes.c_int
        self._cuStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
        self._cuStreamCreate.restype = ctypes.c_int
        self._cuStreamDestroy.argtypes = [ctypes.c_void_p]
        self._cuStreamDestroy.restype = ctypes.c_int
        self._cuStreamSync.argtypes = [ctypes.c_void_p]
        self._cuStreamSync.restype = ctypes.c_int
        self._cuMemcpyHtoDAsync.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        self._cuMemcpyHtoDAsync.restype = ctypes.c_int
        self._cuMemcpyDtoHAsync.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p]
        self._cuMemcpyDtoHAsync.restype = ctypes.c_int

        self._dev_handle = None
        self._ctx_handle = None

    def _sym(self, *names):
        for name in names:
            fn = getattr(self._lib, name, None)
            if fn is not None:
                return fn
        raise ImportError('Khong tim thay symbol %s trong libcuda.so' % (names,))

    @staticmethod
    def _load_lib():
        found = ctypes.util.find_library('cuda')
        cands = list(_LIBCUDA_CANDIDATES) + ([found] if found else [])
        last_err = None
        for name in cands:
            try:
                return ctypes.CDLL(name)
            except OSError as exc:
                last_err = exc
        raise ImportError('Khong nap duoc libcuda.so: %s' % last_err)

    def _check(self, err, fn_name):
        if int(err) != 0:
            raise RuntimeError('CUDA Driver %s that bai (ma loi %d)' % (fn_name, int(err)))

    def init_context(self, dev_ordinal=0):
        self._check(self._cuInit(0), 'cuInit')
        dev = ctypes.c_int()
        self._check(self._cuDeviceGet(ctypes.byref(dev), int(dev_ordinal)), 'cuDeviceGet')
        ctx = ctypes.c_void_p()
        self._check(self._cuPrimaryCtxRetain(ctypes.byref(ctx), dev.value), 'cuDevicePrimaryCtxRetain')
        self._dev_handle = int(dev.value)
        self._ctx_handle = int(ctx.value)

    def push(self):
        self._check(self._cuCtxPush(ctypes.c_void_p(self._ctx_handle)), 'cuCtxPushCurrent')

    def pop(self):
        popped = ctypes.c_void_p()
        self._cuCtxPop(ctypes.byref(popped))

    def detach(self):
        if self._dev_handle is not None:
            try:
                self._cuPrimaryCtxRelease(int(self._dev_handle))
            except Exception:
                pass
            self._dev_handle = None
            self._ctx_handle = None

    def malloc(self, nbytes):
        dptr = ctypes.c_uint64()
        self._check(self._cuMemAlloc(ctypes.byref(dptr), int(nbytes)), 'cuMemAlloc')
        return int(dptr.value)

    def free(self, ptr_int):
        if ptr_int:
            self._cuMemFree(ctypes.c_uint64(int(ptr_int)))

    def create_stream(self):
        stream = ctypes.c_void_p()
        self._check(self._cuStreamCreate(ctypes.byref(stream), 0), 'cuStreamCreate')
        return int(stream.value)

    def destroy_stream(self, stream_int):
        if stream_int:
            self._cuStreamDestroy(ctypes.c_void_p(int(stream_int)))

    def sync_stream(self, stream_int):
        self._check(self._cuStreamSync(ctypes.c_void_p(int(stream_int))), 'cuStreamSynchronize')

    def memcpy_htod_async(self, dst_dev_int, host_arr, stream_int):
        self._check(
            self._cuMemcpyHtoDAsync(
                ctypes.c_uint64(int(dst_dev_int)),
                ctypes.c_void_p(int(host_arr.ctypes.data)),
                int(host_arr.nbytes),
                ctypes.c_void_p(int(stream_int)),
            ),
            'cuMemcpyHtoDAsync')

    def memcpy_dtoh_async(self, host_arr, src_dev_int, stream_int):
        self._check(
            self._cuMemcpyDtoHAsync(
                ctypes.c_void_p(int(host_arr.ctypes.data)),
                ctypes.c_uint64(int(src_dev_int)),
                int(host_arr.nbytes),
                ctypes.c_void_p(int(stream_int)),
            ),
            'cuMemcpyDtoHAsync')


class _CudartRuntime(object):
    """Du phong cap 2: CUDA Runtime C API (`libcudart.so`)."""

    HTOD = 1
    DTOH = 2

    def __init__(self, lib=None):
        if lib is None:
            lib = self._load_lib()
        self._lib = lib
        self._lib.cudaSetDevice.argtypes = [ctypes.c_int]
        self._lib.cudaSetDevice.restype = ctypes.c_int
        self._lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self._lib.cudaMalloc.restype = ctypes.c_int
        self._lib.cudaFree.argtypes = [ctypes.c_void_p]
        self._lib.cudaFree.restype = ctypes.c_int
        self._lib.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self._lib.cudaStreamCreate.restype = ctypes.c_int
        self._lib.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
        self._lib.cudaStreamDestroy.restype = ctypes.c_int
        self._lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
        self._lib.cudaStreamSynchronize.restype = ctypes.c_int
        self._lib.cudaMemcpyAsync.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
        self._lib.cudaMemcpyAsync.restype = ctypes.c_int

    @staticmethod
    def _load_lib():
        found = ctypes.util.find_library('cudart')
        cands = list(_CUDART_CANDIDATES) + ([found] if found else [])
        last_err = None
        for name in cands:
            try:
                return ctypes.CDLL(name)
            except OSError as exc:
                last_err = exc
        raise ImportError('Khong nap duoc libcudart.so: %s' % last_err)

    def _check(self, err, fn_name):
        if int(err) != 0:
            raise RuntimeError('CUDA Runtime %s that bai (ma loi %d)' % (fn_name, int(err)))

    def set_device(self, dev=0):
        self._check(self._lib.cudaSetDevice(int(dev)), 'cudaSetDevice')

    def init_context(self, dev=0):
        self.set_device(dev)
        self._check(self._lib.cudaFree(ctypes.c_void_p(0)), 'cudaFree(0)')

    def malloc(self, nbytes):
        ptr = ctypes.c_void_p()
        self._check(self._lib.cudaMalloc(ctypes.byref(ptr), int(nbytes)), 'cudaMalloc')
        return int(ptr.value)

    def free(self, ptr_int):
        if ptr_int:
            self._lib.cudaFree(ctypes.c_void_p(int(ptr_int)))

    def create_stream(self):
        stream = ctypes.c_void_p()
        self._check(self._lib.cudaStreamCreate(ctypes.byref(stream)), 'cudaStreamCreate')
        return int(stream.value)

    def destroy_stream(self, stream_int):
        if stream_int:
            self._lib.cudaStreamDestroy(ctypes.c_void_p(int(stream_int)))

    def sync_stream(self, stream_int):
        self._check(self._lib.cudaStreamSynchronize(ctypes.c_void_p(int(stream_int))), 'cudaStreamSynchronize')

    def memcpy_htod_async(self, dst_dev_int, host_arr, stream_int):
        self._check(
            self._lib.cudaMemcpyAsync(
                ctypes.c_void_p(int(dst_dev_int)),
                ctypes.c_void_p(int(host_arr.ctypes.data)),
                int(host_arr.nbytes), self.HTOD, ctypes.c_void_p(int(stream_int)),
            ),
            'cudaMemcpyAsync(HtoD)')

    def memcpy_dtoh_async(self, host_arr, src_dev_int, stream_int):
        self._check(
            self._lib.cudaMemcpyAsync(
                ctypes.c_void_p(int(host_arr.ctypes.data)),
                ctypes.c_void_p(int(src_dev_int)),
                int(host_arr.nbytes), self.DTOH, ctypes.c_void_p(int(stream_int)),
            ),
            'cudaMemcpyAsync(DtoH)')


class TensorRTEngine(object):
    """Boc engine TensorRT 7/8/10 + tu dong build FP16 + tu test dau ra."""

    def __init__(self, engine_path, onnx_path=None):
        try:
            import tensorrt as trt
        except ImportError as exc:
            raise ImportError('%s (tensorrt chi co tren Jetson Nano).' % exc)

        cuda = None
        cudrv = None
        cudart = None
        try:
            import pycuda.driver as cuda
            cuda.init()
        except ImportError as pycuda_exc:
            try:
                cudrv = _CudaDriverRuntime()
                cudrv.init_context(0)
                print('[TRT] Khong co pycuda -> dung libcuda.so (Driver API ctypes, da luong).')
            except Exception as drv_exc:
                try:
                    cudart = _CudartRuntime()
                    cudart.init_context(0)
                    print('[TRT] Dung du phong libcudart.so.')
                except Exception as rt_exc:
                    raise ImportError('Khong co pycuda (%s), libcuda (%s), cudart (%s)' % (
                        pycuda_exc, drv_exc, rt_exc))

        onnx_sibling = onnx_path or (os.path.splitext(engine_path)[0] + '.onnx')
        if not os.path.isfile(engine_path):
            if not extract_prebuilt_trt_engine(engine_path, onnx_path=onnx_sibling):
                if not auto_build_trt_engine(onnx_sibling, engine_path):
                    raise IOError('Khong thay engine %s va khong build duoc tu %s' % (engine_path, onnx_sibling))

        self._cuda = cuda
        self._cudrv = cudrv
        self._cudart = cudart
        self._ctx = cuda.Device(0).retain_primary_context() if cuda is not None else None
        self._closed = False
        self.engine = None
        self.context = None
        self.stream = None
        self.host, self.dev, self.names, self.shapes = [], [], [], []
        self.in_idx, self.out_idx = [], []
        self.bindings = []
        self._new_api = False
        self._lock = threading.Lock()

        logger = trt.Logger(trt.Logger.WARNING)
        if self._ctx is not None:
            self._ctx.push()
            try:
                self._build(trt, engine_path, onnx_sibling, logger)
            except BaseException:
                self._ctx.pop()
                self.close()
                raise
            self._ctx.pop()
        elif self._cudrv is not None:
            self._cudrv.push()
            try:
                self._build(trt, engine_path, onnx_sibling, logger)
            except BaseException:
                self._cudrv.pop()
                self.close()
                raise
            self._cudrv.pop()
        else:
            try:
                self._cudart.set_device(0)
                self._build(trt, engine_path, onnx_sibling, logger)
            except BaseException:
                self.close()
                raise

    def _release_buffers_locked(self):
        self.context = None
        self.engine = None
        if self._cuda is None:
            rt = self._cudrv if self._cudrv is not None else self._cudart
            if rt is not None:
                for ptr in self.dev:
                    try:
                        rt.free(ptr)
                    except Exception:
                        pass
                if self.stream:
                    try:
                        rt.destroy_stream(self.stream)
                    except Exception:
                        pass
        self.stream = None
        self.dev, self.host, self.bindings = [], [], []

    def _alloc(self, name, shape, dtype, is_input):
        idx = len(self.host)
        n_elems = int(np.prod(shape))
        if self._cuda is not None:
            host = self._cuda.pagelocked_empty(n_elems, dtype)
            dev = self._cuda.mem_alloc(host.nbytes)
        elif self._cudrv is not None:
            host = np.empty(n_elems, dtype=dtype)
            dev = self._cudrv.malloc(host.nbytes)
        else:
            host = np.empty(n_elems, dtype=dtype)
            dev = self._cudart.malloc(host.nbytes)
        self.host.append(host)
        self.dev.append(dev)
        self.names.append(name)
        self.shapes.append(shape)
        (self.in_idx if is_input else self.out_idx).append(idx)

    def _load_and_alloc_locked(self, trt, engine_path, logger):
        runtime = trt.Runtime(logger)
        with open(engine_path, 'rb') as fh:
            self.engine = runtime.deserialize_cuda_engine(fh.read())
        if self.engine is None:
            return False
        self.context = self.engine.create_execution_context()
        if self.context is None:
            self.engine = None
            return False
        self._new_api = hasattr(self.engine, 'num_io_tensors')
        self.host, self.dev, self.names, self.shapes = [], [], [], []
        self.in_idx, self.out_idx = [], []
        if self._new_api:
            for i in range(self.engine.num_io_tensors):
                nm = self.engine.get_tensor_name(i)
                is_in = (self.engine.get_tensor_mode(nm) == trt.TensorIOMode.INPUT)
                self._alloc(nm, tuple(self.engine.get_tensor_shape(nm)),
                            trt.nptype(self.engine.get_tensor_dtype(nm)), is_in)
        else:
            for i in range(self.engine.num_bindings):
                self._alloc(self.engine.get_binding_name(i),
                            tuple(self.engine.get_binding_shape(i)),
                            trt.nptype(self.engine.get_binding_dtype(i)),
                            self.engine.binding_is_input(i))
        if not self.in_idx or not self.out_idx:
            raise RuntimeError('Engine thieu input/output: %s' % (self.names,))
        if self._cuda is not None:
            self.stream = self._cuda.Stream()
        elif self._cudrv is not None:
            self.stream = self._cudrv.create_stream()
        else:
            self.stream = self._cudart.create_stream()
        self.bindings = [int(d) for d in self.dev]
        return True

    def _self_test_locked(self):
        i0 = self.in_idx[0]
        x0 = np.zeros(self.shapes[i0], dtype=self.host[i0].dtype)
        outs = self._infer_locked(x0)
        for nm, arr in outs.items():
            if not np.isfinite(arr).all():
                raise RuntimeError('Output %s chua NaN/Inf' % nm)
            if float(np.max(np.abs(arr))) == 0.0:
                raise RuntimeError('Output %s toan 0' % nm)

    def _build(self, trt, engine_path, onnx_sibling, logger):
        loaded = self._load_and_alloc_locked(trt, engine_path, logger)
        need_rebuild = not loaded
        reason = 'deserialize tra ve None'
        if loaded:
            try:
                self._self_test_locked()
            except Exception as exc:
                need_rebuild = True
                reason = str(exc)

        if need_rebuild and os.path.isfile(onnx_sibling):
            print('[TRT] Engine %s khong hop (%s) -> tu dong build lai FP16 tu %s...'
                  % (engine_path, reason, onnx_sibling))
            sys.stdout.flush()
            self._release_buffers_locked()
            gc.collect()
            if auto_build_trt_engine(onnx_sibling, engine_path):
                loaded = self._load_and_alloc_locked(trt, engine_path, logger)
                if loaded:
                    self._self_test_locked()
                    need_rebuild = False

        if need_rebuild or self.engine is None:
            raise RuntimeError('TensorRT khong chay duoc %s (%s). Chay: python3 tools/setup_jetson_models.py --force'
                               % (engine_path, reason))

    def _run_trt_exec(self, stream_handle):
        if self._new_api:
            for nm, d in zip(self.names, self.dev):
                self.context.set_tensor_address(nm, int(d))
            ok = self.context.execute_async_v3(stream_handle=stream_handle)
            if ok is False:
                raise RuntimeError('TensorRT execute_async_v3 tra ve False')
            return
        ok = self.context.execute_async_v2(bindings=self.bindings, stream_handle=stream_handle)
        if ok is False and hasattr(self.context, 'execute_v2'):
            ok = self.context.execute_v2(bindings=self.bindings)
        if ok is False and hasattr(self.context, 'execute_async'):
            try:
                ok = self.context.execute_async(batch_size=1, bindings=self.bindings, stream_handle=stream_handle)
            except TypeError:
                pass
        if ok is False:
            raise RuntimeError('TensorRT execute tra ve False (shapes=%s)' % (self.shapes,))

    def _infer_locked(self, x):
        i0 = self.in_idx[0]
        np.copyto(self.host[i0], x.ravel())
        if self._cuda is not None:
            cuda = self._cuda
            cuda.memcpy_htod_async(self.dev[i0], self.host[i0], self.stream)
            self._run_trt_exec(self.stream.handle)
            for i in self.out_idx:
                cuda.memcpy_dtoh_async(self.host[i], self.dev[i], self.stream)
            self.stream.synchronize()
        elif self._cudrv is not None:
            drv = self._cudrv
            drv.memcpy_htod_async(self.dev[i0], self.host[i0], self.stream)
            self._run_trt_exec(int(self.stream))
            for i in self.out_idx:
                drv.memcpy_dtoh_async(self.host[i], self.dev[i], self.stream)
            drv.sync_stream(self.stream)
        else:
            rt = self._cudart
            rt.memcpy_htod_async(self.dev[i0], self.host[i0], self.stream)
            rt.sync_stream(self.stream)
            if not self._new_api and hasattr(self.context, 'execute_v2'):
                ok = self.context.execute_v2(bindings=self.bindings)
                if ok is False:
                    raise RuntimeError('TensorRT execute_v2 tra ve False')
            else:
                self._run_trt_exec(0)
            for i in self.out_idx:
                rt.memcpy_dtoh_async(self.host[i], self.dev[i], self.stream)
            rt.sync_stream(self.stream)
        return dict((self.names[i], self.host[i].reshape(self.shapes[i]).copy()) for i in self.out_idx)

    def infer(self, x):
        with self._lock:
            if self._closed:
                raise RuntimeError('TensorRTEngine da dong')
            if self._ctx is not None:
                self._ctx.push()
                try:
                    return self._infer_locked(x)
                finally:
                    self._ctx.pop()
            if self._cudrv is not None:
                self._cudrv.push()
                try:
                    return self._infer_locked(x)
                finally:
                    self._cudrv.pop()
            self._cudart.set_device(0)
            return self._infer_locked(x)

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._ctx is not None:
                try:
                    self._ctx.push()
                    try:
                        self._release_buffers_locked()
                    finally:
                        self._ctx.pop()
                    self._ctx.detach()
                except Exception:
                    pass
                self._ctx = None
            elif self._cudrv is not None:
                try:
                    self._cudrv.push()
                    try:
                        self._release_buffers_locked()
                    finally:
                        self._cudrv.pop()
                    self._cudrv.detach()
                except Exception:
                    pass
                self._cudrv = None
            elif self._cudart is not None:
                try:
                    self._cudart.set_device(0)
                    self._release_buffers_locked()
                except Exception:
                    pass
                self._cudart = None
