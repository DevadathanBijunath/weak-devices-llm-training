"""Messages between devices: a small JSON header plus raw bytes. No pickle, so a message cannot run code."""
import hashlib, hmac, json, os, struct
import numpy as np

MAX_HEADER, MAX_BODY = 64 * 1024, 512 * 1024 * 1024

def send(sock, header, body=b''):
    h = json.dumps({**header, 'len': len(body)}).encode()
    sock.sendall(struct.pack('>I', len(h)) + h)
    if body: sock.sendall(body)
    return 4 + len(h) + len(body)

def _exact(sock, n):
    buf = bytearray(n); view = memoryview(buf); got = 0
    while got < n:
        k = sock.recv_into(view[got:])
        if k == 0: raise ConnectionError('other side closed the connection')
        got += k
    return bytes(buf)

def recv(sock, max_body=MAX_BODY):
    n = struct.unpack('>I', _exact(sock, 4))[0]
    if n > MAX_HEADER: raise ConnectionError('header too large')
    try:
        h = json.loads(_exact(sock, n)); size = h['len']
    except (ValueError, KeyError, TypeError) as e: raise ConnectionError('bad header') from e
    if type(size) is not int or not 0 <= size <= max_body: raise ConnectionError('body too large')
    return h, _exact(sock, size)

def token(): return os.environ.get('NETWORK_TOKEN', '')
def proof(tok, nonce): return hmac.new(tok.encode(), nonce.encode(), hashlib.sha256).hexdigest()

# ---- number formats ----
BYTES = {'f32': 4, 'f16': 2, 'int8': 1}

def encode(v, fmt, sizes):
    """v: flat float32 array; sizes: length of each tensor inside it."""
    if fmt == 'f32': return v.astype('<f4').tobytes()
    if fmt == 'f16': return np.clip(v, -65504, 65504).astype('<f2').tobytes()
    scales, parts, i = [], [], 0
    for n in sizes:
        t = v[i:i + n]; i += n
        s = float(np.abs(t).max()) / 127 or 1.0
        scales.append(s); parts.append(np.rint(t / s).astype(np.int8))
    return np.array(scales, '<f4').tobytes() + np.concatenate(parts).tobytes()

def cut(b, fmt, tensors, idx):
    """Take part of an encoded update without rounding again, so every device applies exactly the same change."""
    k = 4 * tensors if fmt == 'int8' else 0; kind = {'f32': '<f4', 'f16': '<f2', 'int8': np.int8}[fmt]
    return b[:k] + np.frombuffer(b, kind, offset=k)[idx].tobytes()

def decode(b, fmt, sizes):
    total = sum(sizes); want = total * BYTES[fmt] + (4 * len(sizes) if fmt == 'int8' else 0)
    if len(b) != want: raise ValueError(f'expected {want} bytes, got {len(b)}')
    if fmt == 'f32': v = np.frombuffer(b, '<f4').astype(np.float32)
    elif fmt == 'f16': v = np.frombuffer(b, '<f2').astype(np.float32)
    else:
        s = np.frombuffer(b, '<f4', len(sizes)); v = np.frombuffer(b, np.int8, offset=4 * len(sizes)).astype(np.float32)
        v *= np.repeat(s, sizes)
    if not np.isfinite(v).all(): raise ValueError('update contains NaN or infinity')
    return v
