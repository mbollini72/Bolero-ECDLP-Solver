#!/usr/bin/env python3
"""
Armadillo ECDLP Distributed Solver -- Server
Cyberpunk Dashboard + REST API for coordinating GPU workers

Usage:
    pip install fastapi uvicorn
    python server.py --cert 0 --codename "OPERAZIONE FULMINE"
    python server.py --v964 --codename "TEST_V964"
"""

SERVER_VERSION = "2.3.8"
MIN_AGENT_VERSION = "2.3.8"   # HARDCODED: v2.3.8 required (negation-map DP fix)

import argparse, asyncio, base64, hashlib, json, math, os, secrets, struct, sys, threading, time, uuid
from collections import deque
from datetime import datetime
from urllib.parse import parse_qs

try:
    from fastapi import FastAPI, Request, Query, Cookie, Response
    from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, FileResponse, PlainTextResponse
    import uvicorn
except ImportError:
    print("Install dependencies: pip install fastapi uvicorn")
    sys.exit(1)

# ================================================================
# GF(2^113) Arithmetic -- pure Python (for solution verification)
# Curve: y^2 + xy = x^3 + x^2 + 1 over GF(2^113)
# Irreducible: x^113 + x^9 + 1
# ================================================================
FIELD_BITS = 113
FIELD_MOD = (1 << 113) | (1 << 9) | 1
MASK_113 = (1 << 113) - 1

def gf2_add(a, b):
    return a ^ b

def gf2_reduce(a):
    while a >> FIELD_BITS:
        hi = a >> FIELD_BITS
        a = (a & MASK_113) ^ hi ^ (hi << 9)
    return a

def gf2_mul(a, b):
    r = 0
    while b:
        if b & 1:
            r ^= a
        b >>= 1
        a <<= 1
        if a >> FIELD_BITS:
            a = (a & MASK_113) ^ (a >> FIELD_BITS) ^ ((a >> FIELD_BITS) << 9)
    return gf2_reduce(r)

def gf2_sqr(a):
    return gf2_mul(a, a)

def gf2_inv(a):
    """a^(-1) = a^(2^113 - 2) via repeated square-and-multiply"""
    if a == 0:
        return 0
    r = a
    for _ in range(111):
        r = gf2_mul(gf2_sqr(r), a)
    return gf2_sqr(r)

# ================================================================
# Elliptic Curve Operations (affine)
# ================================================================
def ec_add(p, q):
    if p is None: return q
    if q is None: return p
    x1, y1 = p; x2, y2 = q
    if x1 == x2:
        if y1 == (x2 ^ y2): return None
        if y1 == y2: return ec_dbl(p)
        return None
    lam = gf2_mul(y1 ^ y2, gf2_inv(x1 ^ x2))
    x3 = gf2_reduce(gf2_sqr(lam) ^ lam ^ x1 ^ x2 ^ 1)
    y3 = gf2_reduce(gf2_mul(lam, x1 ^ x3) ^ x3 ^ y1)
    return (x3, y3)

def ec_dbl(p):
    if p is None: return None
    x, y = p
    if x == 0: return None
    lam = x ^ gf2_mul(y, gf2_inv(x))
    x3 = gf2_reduce(gf2_sqr(lam) ^ lam ^ 1)
    y3 = gf2_reduce(gf2_sqr(x) ^ gf2_mul(lam ^ 1, x3))
    return (x3, y3)

def ec_mul(k, p):
    if k == 0 or p is None: return None
    result = None; addend = p
    while k:
        if k & 1: result = ec_add(result, addend)
        addend = ec_dbl(addend)
        k >>= 1
    return result

def ec_canon_x(x):
    """Find Frobenius-canonical x: lex-min of x, x^2, x^4, ..., x^(2^112)"""
    best = x
    cur = x
    for _ in range(112):
        cur = gf2_sqr(cur)
        if cur < best:
            best = cur
    return best

def validate_dp(cx_hi, cx_lo, a_hi, a_lo, b_hi, b_lo, frob, proj):
    """Verify a DP: check that a*G + b*Q canonicalizes to (cx_hi, cx_lo).
    Returns True if valid, False if invalid."""
    try:
        a = (a_hi << 64) | a_lo
        b = (b_hi << 64) | b_lo
        cx = (cx_hi << 64) | cx_lo
        G = (int(proj.gx, 16), int(proj.gy, 16))
        Q = (int(proj.qx, 16), int(proj.qy, 16))
        P = ec_add(ec_mul(a, G), ec_mul(b, Q))
        if P is None:
            return False
        canon = ec_canon_x(P[0])
        return canon == cx
    except Exception:
        return False

# DP validation state
_dp_validation_errors = {}  # worker_id -> error count
DP_VALIDATION_SAMPLE_RATE = 100  # validate 1 in N DPs
DP_VALIDATION_BAN_THRESHOLD = 3  # ban after N failures

def _schedule_dp_validation(wid, cx_hi, cx_lo, a_hi, a_lo, b_hi, b_lo, frob, proj):
    """Schedule async DP validation in a background thread."""
    def _validate():
        valid = validate_dp(cx_hi, cx_lo, a_hi, a_lo, b_hi, b_lo, frob, proj)
        if not valid:
            errors = _dp_validation_errors.get(wid, 0) + 1
            _dp_validation_errors[wid] = errors
            w = state.workers.get(wid)
            who = w.name if w else wid[:8]
            state.log(f"[GUARD] DP validation FAILED for {who} ({errors}/{DP_VALIDATION_BAN_THRESHOLD})")
            if errors >= DP_VALIDATION_BAN_THRESHOLD:
                with state.lock:
                    if wid in state.workers:
                        state.log(f"[GUARD] BANNED {who} — {errors} invalid DPs")
                        del state.workers[wid]
    threading.Thread(target=_validate, daemon=True).start()

def version_ok(v):
    """Check if agent version >= MIN_AGENT_VERSION"""
    try:
        parts = [int(x) for x in v.strip().split(".")]
        minimum = [int(x) for x in MIN_AGENT_VERSION.split(".")]
        return parts >= minimum
    except:
        return False

def has_active_project():
    """Check if any unsolved project exists. Returns False when server is idle."""
    if not hasattr(state, 'projects') or not state.projects:
        return False
    projects = state.projects.values() if isinstance(state.projects, dict) else state.projects
    return any(not getattr(p, 'solved', False) for p in projects)

# ================================================================
# Constants
# ================================================================
# Subgroup order: must match SC_ORDER in ec_fast.cuh (112-bit)
ORDER = 0x000000FFFFFFFFFFFFFFFDBF91AF6DEA73
N_EFF = ORDER // 226      # Frobenius 113x + negation 2x (v2.3.0 solver has negation map)
DP_CHECK_INTERVAL = 1       # v1.5.0 agents check DP every step (per-step affine norm)
ITERS_PER_DP = DP_CHECK_INTERVAL * (1 << 25)   # expected iters per DP (dp_bits=25)

# Frobenius eigenvalue: tau^2 - tau + 2 = 0 (mod ORDER), tau(x,y) = (x^2, y^2)
# lambda is the scalar such that tau(P) = lambda * P on the subgroup of order ORDER
def _compute_frobenius_lambda():
    neg7 = (-7) % ORDER
    sqrt_neg7 = pow(neg7, (ORDER + 1) // 4, ORDER)
    if (sqrt_neg7 * sqrt_neg7) % ORDER != neg7:
        sqrt_neg7 = (ORDER - sqrt_neg7) % ORDER
    inv2 = pow(2, ORDER - 2, ORDER)
    lam = ((1 + sqrt_neg7) * inv2) % ORDER
    if (lam * lam - lam + 2) % ORDER != 0:
        lam = ((1 - sqrt_neg7) * inv2) % ORDER
    assert (lam * lam - lam + 2) % ORDER == 0, "Frobenius lambda verification failed"
    return lam
FROBENIUS_LAMBDA = _compute_frobenius_lambda()
MAX_ITERS_PER_DP = ITERS_PER_DP * 3             # 3Ã— tolerance (generous for stats variance)

ENC_CERTS = [
    # Example certificates — replace with your target's extracted parameters.
    # Use tools/akt_to_solver.py to extract from Armadillo Key Tool (.akt) output.
    # Format: {"basep":"HEX", "gx":"029HEX", "gy":"029HEX", "qx":"029HEX", "qy":"029HEX"}
]

V964 = {"gx":"1C1A1BB26597755705B9D996CC209","gy":"7229DDE3CDDFAC01016B1E84D648",
        "qx":"4CA5BE7E12F5B8C8CAA93744E99","qy":"788BCC901CC832FAA020610A14EB"}

DP_TABLE_CAP_BITS = 29   # 2^29 = 536M slots, ~28 GB

# ================================================================
# DPHashTable -- flat bytearray open-addressing hash table for DPs
# ================================================================
class DPHashTable:
    """Open-addressing hash table with linear probing for distinguished points.

    Backed by a single bytearray. Fixed capacity, no resize.
    Append-only during normal operation (entries never modified or deleted,
    except via clear() for project reset).

    Entry layout (56 bytes, same as on-disk format):
        cx_hi(8) + cx_lo(8) + a_hi(8) + a_lo(8) + b_hi(8) + b_lo(8) + frob(4) + flags(1) + pad(3)

    Lock-free save: the bytearray can be scanned without holding any lock
    because inserts are atomic under CPython's GIL (single struct.pack_into call)
    and entries are append-only (flags goes 0->1, never back).
    """

    ENTRY_SIZE = 56
    FLAGS_OFFSET = 52
    GOLDEN = 0x9E3779B97F4A7C15
    MASK64 = 0xFFFFFFFFFFFFFFFF
    _HT_FMT = struct.Struct('<QQQQQQiB3x')   # hash table entry (with flags byte)
    _DISK_FMT = struct.Struct('<QQQQQQi4x')   # disk v1 entry (4-byte padding)
    MAGIC = 0x4450485456320001                 # "DPHTV2\x00\x01"

    def __init__(self, cap_bits=28):
        self._cap_bits = cap_bits
        self._capacity = 1 << cap_bits
        self._mask = self._capacity - 1
        self._count = 0
        mem_gb = self._capacity * self.ENTRY_SIZE / (1 << 30)
        print(f"[DPHT] Allocating hash table: 2^{cap_bits} = {self._capacity:,} slots, {mem_gb:.1f} GB")
        t0 = time.time()
        try:
            self._buf = bytearray(self._capacity * self.ENTRY_SIZE)
        except MemoryError:
            print(f"[FATAL] Cannot allocate {mem_gb:.1f} GB for DPHashTable. Need more RAM.")
            raise
        print(f"[DPHT] Allocated in {time.time() - t0:.1f}s")

    def _hash(self, cx_hi, cx_lo):
        h = ((cx_hi ^ cx_lo) * self.GOLDEN) & self.MASK64
        return h >> (64 - self._cap_bits)

    def __len__(self):
        return self._count

    def __contains__(self, key):
        cx_hi, cx_lo = key
        slot = self._hash(cx_hi, cx_lo)
        buf = self._buf
        esz = self.ENTRY_SIZE
        fo = self.FLAGS_OFFSET
        mask = self._mask
        while True:
            base = slot * esz
            if buf[base + fo] == 0:
                return False
            k_hi = struct.unpack_from('<Q', buf, base)[0]
            k_lo = struct.unpack_from('<Q', buf, base + 8)[0]
            if k_hi == cx_hi and k_lo == cx_lo:
                return True
            slot = (slot + 1) & mask

    def __getitem__(self, key):
        cx_hi, cx_lo = key
        slot = self._hash(cx_hi, cx_lo)
        buf = self._buf
        esz = self.ENTRY_SIZE
        fo = self.FLAGS_OFFSET
        mask = self._mask
        fmt = self._HT_FMT
        while True:
            base = slot * esz
            if buf[base + fo] == 0:
                raise KeyError(key)
            k_hi = struct.unpack_from('<Q', buf, base)[0]
            k_lo = struct.unpack_from('<Q', buf, base + 8)[0]
            if k_hi == cx_hi and k_lo == cx_lo:
                vals = fmt.unpack_from(buf, base)
                return {"a_hi": vals[2], "a_lo": vals[3],
                        "b_hi": vals[4], "b_lo": vals[5], "frob": vals[6]}
            slot = (slot + 1) & mask

    def __setitem__(self, key, value):
        cx_hi, cx_lo = key
        if self._count >= self._capacity * 95 // 100:
            raise RuntimeError(
                f"DPHashTable at {self._count}/{self._capacity} "
                f"({self._count * 100 // self._capacity}%) capacity")
        slot = self._hash(cx_hi, cx_lo)
        buf = self._buf
        esz = self.ENTRY_SIZE
        fo = self.FLAGS_OFFSET
        mask = self._mask
        while True:
            base = slot * esz
            if buf[base + fo] == 0:
                self._HT_FMT.pack_into(buf, base,
                    cx_hi, cx_lo, value["a_hi"], value["a_lo"],
                    value["b_hi"], value["b_lo"], value["frob"], 1)
                self._count += 1
                return
            k_hi = struct.unpack_from('<Q', buf, base)[0]
            k_lo = struct.unpack_from('<Q', buf, base + 8)[0]
            if k_hi == cx_hi and k_lo == cx_lo:
                return  # duplicate key, ignore (append-only)
            slot = (slot + 1) & mask

    def find(self, cx_hi, cx_lo):
        """Single-probe lookup. Returns (base_offset, entry_dict_or_None).
        If not found, base_offset is the empty slot for insert_at()."""
        slot = self._hash(cx_hi, cx_lo)
        buf = self._buf
        esz = self.ENTRY_SIZE
        fo = self.FLAGS_OFFSET
        mask = self._mask
        fmt = self._HT_FMT
        while True:
            base = slot * esz
            if buf[base + fo] == 0:
                return (base, None)
            k_hi = struct.unpack_from('<Q', buf, base)[0]
            k_lo = struct.unpack_from('<Q', buf, base + 8)[0]
            if k_hi == cx_hi and k_lo == cx_lo:
                vals = fmt.unpack_from(buf, base)
                return (base, {"a_hi": vals[2], "a_lo": vals[3],
                               "b_hi": vals[4], "b_lo": vals[5], "frob": vals[6]})
            slot = (slot + 1) & mask

    def insert_at(self, base, cx_hi, cx_lo, a_hi, a_lo, b_hi, b_lo, frob):
        """Insert entry at a known-empty slot offset (from find()).
        The caller must ensure the slot is empty (flags==0)."""
        if self._count >= self._capacity * 95 // 100:
            raise RuntimeError(
                f"DPHashTable at {self._count}/{self._capacity} "
                f"({self._count * 100 // self._capacity}%) capacity")
        self._HT_FMT.pack_into(self._buf, base,
            cx_hi, cx_lo, a_hi, a_lo, b_hi, b_lo, frob, 1)
        self._count += 1

    def clear(self):
        """Reset entire hash table to empty state.
        IMPORTANT: Allocates a NEW buffer instead of zeroing in-place.
        This ensures any concurrent save_to_file() that holds a reference
        to the old buffer can finish safely without corruption."""
        t0 = time.time()
        self._buf = bytearray(self._capacity * self.ENTRY_SIZE)
        self._count = 0
        print(f"[DPHT] Cleared in {time.time() - t0:.1f}s")

    def items(self):
        """Iterate all occupied entries. Yields ((cx_hi, cx_lo), entry_dict).
        Used only by synchronous save_state() (rare -- collision/solution events)."""
        buf = self._buf
        fmt = self._HT_FMT
        esz = self.ENTRY_SIZE
        fo = self.FLAGS_OFFSET
        cap = self._capacity
        for i in range(cap):
            base = i * esz
            if buf[base + fo]:
                vals = fmt.unpack_from(buf, base)
                yield ((vals[0], vals[1]),
                       {"a_hi": vals[2], "a_lo": vals[3],
                        "b_hi": vals[4], "b_lo": vals[5], "frob": vals[6]})

    # Chunked write: spread 28 GB I/O over ~27s instead of spiking for ~13s.
    # Each 64 MB chunk is followed by a 50ms yield to network I/O threads.
    _SAVE_CHUNK = 64 * 1024 * 1024   # 64 MB per chunk
    _SAVE_YIELD = 0.05               # 50 ms sleep between chunks

    def save_to_file(self, path, count_override=None):
        """Save hash table as raw v2 dump with chunked I/O.
        No lock needed (append-only + GIL).
        Format: magic(8) + cap_bits(4) + count(4) + raw_buf.
        count_override: if provided, use this count in the header instead of
        self._count. Used by background save to write the count snapshotted
        under lock, ensuring header count <= actual entries in buffer.

        I/O is chunked (64 MB + 50ms yield) to avoid saturating the disk
        and causing worker heartbeat/DP submission latency spikes."""
        import threading
        buf = self._buf  # Capture reference — safe if clear() replaces _buf
        count = count_override if count_override is not None else self._count
        tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            t0 = time.time()
            with open(tmp, "wb") as f:
                f.write(struct.pack('<QII', self.MAGIC, self._cap_bits, count))
                # Chunked write: spread I/O load to avoid spike
                view = memoryview(buf)
                total = len(view)
                offset = 0
                while offset < total:
                    end = min(offset + self._SAVE_CHUNK, total)
                    f.write(view[offset:end])
                    offset = end
                    if offset < total:
                        time.sleep(self._SAVE_YIELD)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
            elapsed = time.time() - t0
            size_gb = os.path.getsize(path) / (1 << 30)
            print(f"[DPHT] Saved {count:,} entries ({size_gb:.1f} GB) in {elapsed:.1f}s [chunked]")
        except Exception:
            try:
                os.remove(tmp)
            except OSError:
                pass
            raise

    @classmethod
    def load_from_file(cls, path, default_cap_bits=None):
        """Load hash table from file. Auto-detects v1 (compact) vs v2 (raw dump).
        default_cap_bits: used for v1 files; if None, uses DP_TABLE_CAP_BITS global."""
        if default_cap_bits is None:
            default_cap_bits = DP_TABLE_CAP_BITS
        with open(path, "rb") as f:
            header = f.read(16)
        magic = struct.unpack_from('<Q', header, 0)[0]

        if magic == cls.MAGIC:
            # V2 format: raw hash table dump
            file_cap_bits, count = struct.unpack_from('<II', header, 8)
            expected_size = 16 + (1 << file_cap_bits) * cls.ENTRY_SIZE
            actual_size = os.path.getsize(path)
            if actual_size != expected_size:
                raise ValueError(
                    f"V2 file size mismatch: expected {expected_size:,}, got {actual_size:,}")

            target_cap_bits = default_cap_bits

            if file_cap_bits == target_cap_bits:
                # Same capacity -- direct load (fast path)
                ht = cls(file_cap_bits)
                t0 = time.time()
                with open(path, "rb") as f:
                    f.seek(16)
                    mv = memoryview(ht._buf)
                    total = len(ht._buf)
                    pos = 0
                    while pos < total:
                        n = f.readinto(mv[pos:])
                        if n == 0:
                            break
                        pos += n
                    del mv
                ht._count = count
                print(f"[DPHT] Loaded v2: {count:,} entries in {time.time() - t0:.1f}s")
                return ht
            else:
                # Different capacity -- load old buffer then rehash into new table
                print(f"[DPHT] V2 file has cap_bits={file_cap_bits}, target is {target_cap_bits}. Rehashing...")
                t0 = time.time()
                # Read old buffer
                old_capacity = 1 << file_cap_bits
                with open(path, "rb") as f:
                    f.seek(16)
                    old_buf = f.read()
                print(f"[DPHT]   File read in {time.time() - t0:.1f}s, rehashing {count:,} entries...")
                # Create new table with target capacity
                ht = cls(target_cap_bits)
                esz = cls.ENTRY_SIZE
                fo = cls.FLAGS_OFFSET
                ht_fmt = cls._HT_FMT
                disk_fmt = cls._DISK_FMT
                rehashed = 0
                for slot_idx in range(old_capacity):
                    base = slot_idx * esz
                    if old_buf[base + fo] == 0:
                        continue
                    # Extract entry from old buffer
                    cx_hi, cx_lo, a_hi, a_lo, b_hi, b_lo, frob, _flags = \
                        ht_fmt.unpack_from(old_buf, base)
                    # Insert into new table with new hash
                    new_slot = ht._hash(cx_hi, cx_lo)
                    new_buf = ht._buf
                    new_mask = ht._mask
                    while new_buf[new_slot * esz + fo]:
                        new_slot = (new_slot + 1) & new_mask
                    ht_fmt.pack_into(new_buf, new_slot * esz,
                        cx_hi, cx_lo, a_hi, a_lo, b_hi, b_lo, frob, 1)
                    rehashed += 1
                    if rehashed % 10000000 == 0:
                        print(f"[DPHT]   ... {rehashed:,} / {count:,}")
                del old_buf
                ht._count = rehashed
                elapsed = time.time() - t0
                print(f"[DPHT] Rehashed v2: {rehashed:,} entries ({file_cap_bits}->{target_cap_bits}) "
                      f"in {elapsed:.1f}s (load factor: {rehashed * 100 / ht._capacity:.1f}%)")
                if rehashed != count:
                    print(f"[DPHT] WARNING: rehashed {rehashed:,} but file header said {count:,}")
                return ht
        else:
            # V1 format: uint64 count + N * 56-byte entries
            count = struct.unpack('<Q', header[:8])[0]
            ht = cls(default_cap_bits)
            print(f"[DPHT] Loading v1 file: {count:,} entries (migrating to hash table)...")
            t0 = time.time()
            disk_fmt = cls._DISK_FMT
            CHUNK = 50000
            loaded = 0
            with open(path, "rb") as f:
                f.seek(8)
                while loaded < count:
                    batch = min(CHUNK, count - loaded)
                    data = f.read(batch * cls.ENTRY_SIZE)
                    if len(data) < batch * cls.ENTRY_SIZE:
                        print(f"[DPHT] Warning: file truncated at {loaded} entries (expected {count})")
                        batch = len(data) // cls.ENTRY_SIZE
                        if batch == 0:
                            break
                    for i in range(batch):
                        off = i * cls.ENTRY_SIZE
                        cx_hi, cx_lo, a_hi, a_lo, b_hi, b_lo, frob = \
                            disk_fmt.unpack_from(data, off)
                        # Direct insert (bypass __setitem__ dict creation for speed)
                        slot = ht._hash(cx_hi, cx_lo)
                        buf = ht._buf
                        esz = cls.ENTRY_SIZE
                        mask = ht._mask
                        while buf[slot * esz + cls.FLAGS_OFFSET]:
                            slot = (slot + 1) & mask
                        cls._HT_FMT.pack_into(buf, slot * esz,
                            cx_hi, cx_lo, a_hi, a_lo, b_hi, b_lo, frob, 1)
                        ht._count += 1
                    loaded += batch
                    if loaded % 1000000 < CHUNK:
                        print(f"[DPHT]   ... {loaded:,} / {count:,}")
            elapsed = time.time() - t0
            print(f"[DPHT] Loaded v1: {ht._count:,} entries in {elapsed:.1f}s "
                  f"(load factor: {ht._count * 100 / ht._capacity:.1f}%)")
            return ht

# ================================================================
# Data Models
# ================================================================
class Project:
    def __init__(self, codename, target, gx, gy, qx, qy, dp_bits=25, description="", basep=""):
        # Deterministic ID from curve params (same cert = same ID across restarts)
        self.id = hashlib.md5(f"{gx}{gy}{qx}{qy}".encode()).hexdigest()[:8]
        self.codename = codename.upper()
        self.target = target
        self.description = description
        self.gx, self.gy, self.qx, self.qy = gx, gy, qx, qy
        self.dp_bits = dp_bits
        self.basep = basep  # Base point init seed (hex) for keygen
        self.status = "queued"
        self.walk_table = None
        self.walk_table_hash = None  # SHA256 of walk table, persisted in state
        self.dp_table = DPHashTable(cap_bits=DP_TABLE_CAP_BITS)
        self._dp_generation = 0  # Incremented on reset; background save checks this
        self.total_dp = 0
        self.total_iters = 0
        self.collisions = 0
        self.collision_log = deque(maxlen=500)  # Last 500 collisions with details
        self.solution = None
        self.serial = None  # Auto-generated serial when solved
        self.created_at = time.time()
        self.started_at = None
        self.solved_at = None

    def to_dict(self):
        d = {"id": self.id, "codename": self.codename, "target": self.target,
             "description": self.description, "dp_bits": self.dp_bits,
             "gx": self.gx, "gy": self.gy, "qx": self.qx, "qy": self.qy,
             "status": self.status, "total_dp": self.total_dp,
             "total_iters": self.total_iters, "collisions": self.collisions,
             "has_walk_table": self.walk_table is not None,
             "walk_table_hash": self.walk_table_hash,
             "created_at": self.created_at, "started_at": self.started_at,
             "solved_at": self.solved_at, "basep": self.basep}
        if self.solution is not None:
            d["solution"] = f"0x{self.solution:0>34X}"
        if self.serial:
            d["serial"] = self.serial
        return d

class Worker:
    def __init__(self, wid, name, gpu, notes="", version=""):
        self.id = wid
        self.name = name
        self.gpu = gpu
        self.notes = notes
        self.version = version
        self.speed = 0.0
        self.dp_sent = 0
        self.total_iters = 0
        self.total_resets = 0
        self._first_heartbeat = True  # First heartbeat sets baseline (delta=0) to prevent double-count after server restart
        self.last_heartbeat = time.time()
        self.last_speed_heartbeat = 0.0  # dedicated timestamp for speed delta computation
        self.connected_at = time.time()
        self.status = "active"

# ================================================================
# Server State
# ================================================================
class ServerState:
    def __init__(self):
        self.projects = []
        self.workers = {}
        self.leaderboard = {}  # name -> {total_iters, total_dp, sessions}
        self.activity_log = deque(maxlen=200)
        self.lock = threading.Lock()
        self.data_dir = "."
        self._start_time = time.time()
        # Admin authentication
        self.admin_password_hash = ""   # SHA-256(salt + password)
        self.admin_salt = ""
        self.sessions = {}              # session_token -> expiry_time
        self.session_ttl = 86400        # 24 hours
        self.login_attempts = {}        # ip -> (count, first_attempt_time)
        self.max_login_attempts = 10    # per 15-minute window
        self.login_window = 900         # 15 minutes
        self.news = []                  # [{id, timestamp, title, content, pinned}]
        self.chat = deque(maxlen=200)   # [{id, timestamp, name, message}]
        self.recent_dps = deque(maxlen=1000)  # Ring buffer of last N DPs for sampling API

    def hash_password(self, password):
        return hashlib.sha256((self.admin_salt + password).encode()).hexdigest()

    def set_password(self, password):
        self.admin_salt = secrets.token_hex(16)
        self.admin_password_hash = self.hash_password(password)

    def verify_password(self, password):
        return secrets.compare_digest(self.admin_password_hash, self.hash_password(password))

    def create_session(self):
        token = secrets.token_urlsafe(48)
        self.sessions[token] = time.time() + self.session_ttl
        # Purge expired sessions
        now = time.time()
        expired = [t for t, exp in self.sessions.items() if exp < now]
        for t in expired:
            del self.sessions[t]
        return token

    def verify_session(self, token):
        if not token or token not in self.sessions:
            return False
        if self.sessions[token] < time.time():
            del self.sessions[token]
            return False
        return True

    def check_rate_limit(self, ip):
        """Returns True if login is allowed, False if rate-limited"""
        now = time.time()
        if ip in self.login_attempts:
            count, first_time = self.login_attempts[ip]
            if now - first_time > self.login_window:
                self.login_attempts[ip] = (0, now)
                return True
            if count >= self.max_login_attempts:
                return False
        return True

    def record_login_attempt(self, ip):
        now = time.time()
        if ip not in self.login_attempts:
            self.login_attempts[ip] = (1, now)
        else:
            count, first_time = self.login_attempts[ip]
            if now - first_time > self.login_window:
                self.login_attempts[ip] = (1, now)
            else:
                self.login_attempts[ip] = (count + 1, first_time)

    @property
    def active_project(self):
        for p in self.projects:
            if p.status == "active":
                return p
        return None

    def log(self, msg):
        ts = datetime.now().strftime("%H:%M:%S")
        self.activity_log.appendleft(f"[{ts}] {msg}")

    def activate_next(self):
        for p in self.projects:
            if p.status == "queued":
                p.status = "active"
                p.started_at = time.time()
                self.log(f"Project '{p.codename}' activated!")
                return p
        return None

    def update_leaderboard(self, name, iters_delta, dp_delta):
        if name not in self.leaderboard:
            self.leaderboard[name] = {"total_iters": 0, "total_dp": 0, "sessions": 0}
        e = self.leaderboard[name]
        e["total_iters"] += iters_delta
        e["total_dp"] += dp_delta

state = ServerState()

# ================================================================
# Persistence
# ================================================================
def _atomic_write(path, data):
    """Write data to file atomically via temp file + os.replace().
    If crash occurs during write, the original file remains intact.
    data: str (written as utf-8 text) or bytes (written as binary)."""
    tmp = path + ".tmp"
    try:
        if isinstance(data, str):
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
        else:
            with open(tmp, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
        os.replace(tmp, path)
    except:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise

def save_state(save_dp=True):
    """Save leaderboard, projects metadata, and optionally DP table.
    Called from within 'with state.lock:' blocks (collision, admin ops).
    save_dp=True:  full save including 14 GB DP table (collision/solution/reset)
    save_dp=False: metadata-only save (news/project edits -- avoids 15-25s lock)"""
    try:
        d = state.data_dir
        # Leaderboard
        with open(os.path.join(d, "leaderboard.json"), "w") as f:
            json.dump(state.leaderboard, f, indent=2)
        # Projects metadata
        projects_data = []
        for p in state.projects:
            pd = p.to_dict()
            pd["dp_count_in_table"] = len(p.dp_table)
            projects_data.append(pd)
        with open(os.path.join(d, "projects.json"), "w") as f:
            json.dump(projects_data, f, indent=2)
        # Active project DP table (binary) -- only when explicitly requested
        if save_dp:
            proj = state.active_project
            if proj and len(proj.dp_table) > 0:
                path = os.path.join(d, f"dp_{proj.id}.bin")
                proj.dp_table.save_to_file(path)
            # Walk table (saved with project codename for clarity)
            if proj and proj.walk_table:
                wt_path = os.path.join(d, f"walk_{proj.codename}_{proj.id}.bin")
                with open(wt_path, "wb") as f:
                    f.write(proj.walk_table)
                # Also save legacy name for backwards compatibility
                wt_legacy = os.path.join(d, f"walk_{proj.id}.bin")
                if wt_legacy != wt_path:
                    with open(wt_legacy, "wb") as f:
                        f.write(proj.walk_table)
        # News
        if state.news:
            with open(os.path.join(d, "news.json"), "w") as f:
                json.dump(state.news, f, indent=2)
    except Exception as e:
        print(f"[!] Save error: {e}")

def save_state_background():
    """Periodic save with minimal lock time.
    Lock only held for metadata snapshot (<1ms).
    DP table saved lock-free via raw bytearray dump (append-only + GIL safety)."""
    try:
        d = state.data_dir
        # --- Snapshot phase (lock held -- metadata only, sub-millisecond) ---
        t0 = time.time()
        with state.lock:
            lb_json = json.dumps(state.leaderboard, indent=2)
            projects_data = []
            for p in state.projects:
                pd = p.to_dict()
                pd["dp_count_in_table"] = len(p.dp_table)
                projects_data.append(pd)
            proj_json = json.dumps(projects_data, indent=2)
            proj = state.active_project
            # Just grab a reference -- NO snapshot copy needed
            dp_table_ref = proj.dp_table if proj and len(proj.dp_table) > 0 else None
            dp_count = len(dp_table_ref) if dp_table_ref else 0
            dp_id = proj.id if proj else None
            dp_gen = proj._dp_generation if proj else 0
            wt_data = bytes(proj.walk_table) if proj and proj.walk_table else None
            wt_id = proj.id if proj else None
            news_json = json.dumps(state.news, indent=2) if hasattr(state, 'news') and state.news else None
            chat_json = json.dumps(list(state.chat), indent=2) if hasattr(state, 'chat') and state.chat else None
        lock_time = time.time() - t0
        print(f"[SAVE] Snapshot: {dp_count:,} entries, lock held {lock_time:.3f}s")
        # --- Write phase (no lock) ---
        _atomic_write(os.path.join(d, "leaderboard.json"), lb_json)
        _atomic_write(os.path.join(d, "projects.json"), proj_json)
        # DP table: lock-free raw dump (entries are append-only, GIL protects reads)
        if dp_table_ref is not None:
            # Check that project wasn't reset while we were saving metadata
            proj_now = state.active_project
            if proj_now and proj_now.id == dp_id and proj_now._dp_generation == dp_gen:
                dp_path = os.path.join(d, f"dp_{dp_id}.bin")
                dp_table_ref.save_to_file(dp_path, count_override=dp_count)
                elapsed = time.time() - t0
                print(f"[SAVE] Total save cycle: {elapsed:.1f}s")
            else:
                print(f"[SAVE] Skipping DP save -- project was reset during save cycle")
        if wt_data is not None:
            wt_codename = proj.codename if proj else "unknown"
            _atomic_write(os.path.join(d, f"walk_{wt_codename}_{wt_id}.bin"), wt_data)
            # Also legacy name
            _atomic_write(os.path.join(d, f"walk_{wt_id}.bin"), wt_data)
        if news_json is not None:
            _atomic_write(os.path.join(d, "news.json"), news_json)
        if chat_json is not None:
            _atomic_write(os.path.join(d, "chat.json"), chat_json)
    except Exception as e:
        print(f"[!] Background save error: {e}")

def load_state():
    """Load leaderboard and saved project metadata on startup"""
    d = state.data_dir
    # Leaderboard
    lb_path = os.path.join(d, "leaderboard.json")
    if os.path.exists(lb_path):
        try:
            with open(lb_path) as f:
                state.leaderboard = json.load(f)
            print(f"  Loaded leaderboard: {len(state.leaderboard)} entries")
        except: pass
    # Saved project metadata (for restoring total_iters, collisions, etc.)
    proj_path = os.path.join(d, "projects.json")
    state._saved_projects = {}
    if os.path.exists(proj_path):
        try:
            with open(proj_path) as f:
                saved = json.load(f)
            # Handle both array [{...}] and single object {...} (PowerShell ConvertTo-Json unwraps single-element arrays)
            if isinstance(saved, dict):
                saved = [saved]
            for sp in saved:
                state._saved_projects[sp["id"]] = sp
            print(f"  Loaded saved project metadata: {len(saved)} project(s)")
        except Exception as e:
            print(f"  WARNING: Failed to load projects.json: {e}")
    # News
    news_path = os.path.join(d, "news.json")
    if os.path.exists(news_path):
        try:
            with open(news_path) as f:
                state.news = json.load(f)
            print(f"  Loaded news: {len(state.news)} post(s)")
        except: pass
    # Chat
    chat_path = os.path.join(d, "chat.json")
    if os.path.exists(chat_path):
        try:
            with open(chat_path) as f:
                state.chat = deque(json.load(f), maxlen=200)
            print(f"  Loaded chat: {len(state.chat)} message(s)")
        except: pass

def restore_project_metadata(proj):
    """Restore saved metadata (total_iters, collisions, timestamps) from projects.json.
    Also migrates DP/walk files if the old project used a different (random) ID."""
    saved_projects = getattr(state, '_saved_projects', {})
    saved = saved_projects.get(proj.id)
    # Migration: old server used random UUIDs -- find matching project by curve params
    if not saved:
        for old_id, sp in saved_projects.items():
            if (sp.get("gx") == proj.gx and sp.get("gy") == proj.gy and
                sp.get("qx") == proj.qx and sp.get("qy") == proj.qy):
                saved = sp
                # Rename old DP/walk files to new deterministic ID
                d = state.data_dir
                for prefix in ("dp_", "walk_"):
                    old_path = os.path.join(d, f"{prefix}{old_id}.bin")
                    new_path = os.path.join(d, f"{prefix}{proj.id}.bin")
                    if os.path.exists(old_path) and not os.path.exists(new_path):
                        os.rename(old_path, new_path)
                        print(f"  Migrated {prefix}{old_id}.bin -> {prefix}{proj.id}.bin")
                break
    if saved:
        proj.total_iters = saved.get("total_iters", 0)
        proj.collisions = saved.get("collisions", 0)
        if saved.get("started_at"):
            proj.started_at = saved["started_at"]
        if saved.get("created_at"):
            proj.created_at = saved["created_at"]
        if saved.get("basep") and not proj.basep:
            proj.basep = saved["basep"]
        if saved.get("serial"):
            proj.serial = saved["serial"]
        if saved.get("solution"):
            # Restore solution (hex string to int)
            sol = saved["solution"]
            if isinstance(sol, str) and sol.startswith("0x"):
                proj.solution = int(sol, 16)
            elif isinstance(sol, int):
                proj.solution = sol
            proj.status = "solved"
            proj.solved_at = saved.get("solved_at")
        if proj.total_iters > 0:
            print(f"  Restored {proj.codename}: {proj.total_iters:.3e} iterations, {proj.collisions} collisions")

def load_project_dp(proj):
    """Load DP table for a project from disk"""
    d = state.data_dir
    dp_path = os.path.join(d, f"dp_{proj.id}.bin")
    if os.path.exists(dp_path):
        try:
            # Free the empty table from __init__ BEFORE allocating the new one
            proj.dp_table = None
            import gc; gc.collect()
            proj.dp_table = DPHashTable.load_from_file(dp_path)
            proj.total_dp = len(proj.dp_table)
            print(f"  Loaded {len(proj.dp_table):,} DPs for project {proj.codename}")
        except Exception as e:
            print(f"  [!] DP load error: {e}")
    # ── Walk table mathematical verification ──
    def _verify_walk_table(proj):
        """Verify every walk table entry R[i] = c[i]*G + d[i]*Q is on curve.
        Walk table format: 32 entries × 64 bytes each:
          sx(16) + sy(16) + c(16) + d(16) = 64 bytes per entry
        Where sx,sy are point coordinates and c,d are scalar coefficients."""
        import struct
        if not proj.walk_table or len(proj.walk_table) != 2048:
            print(f"  [!] Walk table verification skipped (size={len(proj.walk_table) if proj.walk_table else 0})")
            return
        G = (int(proj.gx, 16), int(proj.gy, 16))
        Q = (int(proj.qx, 16), int(proj.qy, 16))
        n_entries = len(proj.walk_table) // 64
        passed = 0
        for i in range(n_entries):
            off = i * 64
            # Unpack: sx_lo(8) sx_hi(8) sy_lo(8) sy_hi(8) c_lo(8) c_hi(8) d_lo(8) d_hi(8)
            vals = struct.unpack_from('<QQQQQQQQ', proj.walk_table, off)
            sx = (vals[1] << 64) | vals[0]
            sy = (vals[3] << 64) | vals[2]
            c_val = (vals[5] << 64) | vals[4]
            d_val = (vals[7] << 64) | vals[6]
            # Verify R[i] is on curve: y^2 + xy = x^3 + x^2 + 1
            lhs = gf2_mul(sy, sy) ^ gf2_mul(sx, sy)  # y^2 + xy
            rhs = gf2_mul(gf2_mul(sx, sx), sx) ^ gf2_mul(sx, sx) ^ 1  # x^3 + x^2 + 1
            on_curve = (lhs == rhs)
            # Verify R[i] = c[i]*G + d[i]*Q
            cG = ec_mul(c_val, G)
            dQ = ec_mul(d_val, Q)
            R = ec_add(cG, dQ)
            coeff_ok = R is not None and R[0] == sx and R[1] == sy
            if on_curve and coeff_ok:
                passed += 1
            else:
                print(f"  [FAIL] Walk entry {i}: on_curve={on_curve} coeff_ok={coeff_ok}")
                if R:
                    print(f"    Expected: ({sx:034X}, {sy:034X})")
                    print(f"    Got:      ({R[0]:034X}, {R[1]:034X})")
        if passed == n_entries:
            print(f"  Walk table verified: {passed}/{n_entries} entries OK ✓")
        else:
            print(f"  [CRITICAL] Walk table verification: {passed}/{n_entries} FAILED!")
            print(f"  Walk table may be corrupted or from a different curve!")
            proj.walk_table = None  # Invalidate
            proj.walk_table_hash = None

    # Walk table — ROCK SOLID loading with hash verification
    # Try new naming convention first, then legacy
    wt_path_new = os.path.join(d, f"walk_{proj.codename}_{proj.id}.bin")
    wt_path_legacy = os.path.join(d, f"walk_{proj.id}.bin")
    wt_path = wt_path_new if os.path.exists(wt_path_new) else wt_path_legacy
    sp = state._saved_projects.get(proj.id) if hasattr(state, '_saved_projects') else None
    saved_hash = sp.get("walk_table_hash") if sp else None
    if os.path.exists(wt_path):
        try:
            with open(wt_path, "rb") as f:
                wt_data = f.read()
            wt_hash = hashlib.sha256(wt_data).hexdigest()
            if saved_hash and wt_hash != saved_hash:
                print(f"  [CRITICAL] Walk table hash MISMATCH for {proj.codename}!")
                print(f"    File hash:   {wt_hash}")
                print(f"    Stored hash: {saved_hash}")
                print(f"    Walk table REJECTED — DPs would be incompatible!")
                print(f"    Action: delete DP table and restart, or restore original walk table")
            else:
                proj.walk_table = wt_data
                proj.walk_table_hash = wt_hash
                print(f"  Loaded walk table for {proj.codename} ({len(wt_data)} bytes, hash={wt_hash[:16]}...)")
                # MATHEMATICAL VERIFICATION: every R[i] = c[i]*G + d[i]*Q must be on curve
                _verify_walk_table(proj)
                # Migrate to new naming convention if loaded from legacy path
                if wt_path == wt_path_legacy and wt_path_legacy != wt_path_new:
                    try:
                        import shutil
                        shutil.copy2(wt_path_legacy, wt_path_new)
                        print(f"  Migrated walk table to: {os.path.basename(wt_path_new)}")
                    except: pass
        except Exception as e:
            print(f"  [!] Walk table load error: {e}")
    elif saved_hash:
        print(f"  [CRITICAL] Walk table FILE MISSING for {proj.codename}!")
        print(f"    Expected hash: {saved_hash}")
        print(f"    Searched: {wt_path_new}, {wt_path_legacy}")
        print(f"    DP table has {proj.total_dp:,} entries — ALL INCOMPATIBLE without original walk table!")
        print(f"    DO NOT let agents generate a new walk table!")
    else:
        print(f"  No walk table for {proj.codename} (new project, awaiting first agent)")

# ================================================================
# Collision Detection
# ================================================================
def try_solve_collision(a1_hi, a1_lo, b1_hi, b1_lo, a2_hi, a2_lo, b2_hi, b2_lo):
    """Compute k = (a1-a2) * (b2-b1)^(-1) mod n  (same-frob, d=0)"""
    a1 = (a1_hi << 64) | a1_lo
    a2 = (a2_hi << 64) | a2_lo
    b1 = (b1_hi << 64) | b1_lo
    b2 = (b2_hi << 64) | b2_lo
    da = (a1 - a2) % ORDER
    db = (b2 - b1) % ORDER
    if db == 0:
        return None
    db_inv = pow(db, ORDER - 2, ORDER)
    return (da * db_inv) % ORDER

def try_solve_collision_frobenius(a_new_hi, a_new_lo, b_new_hi, b_new_lo,
                                  a_old_hi, a_old_lo, b_old_hi, b_old_lo,
                                  frob_new, frob_old, proj):
    """Frobenius-aware collision resolution.
    When two DPs have the same canonical x but different (a,b), they may be at
    different Frobenius orbit positions. Uses stored frob_idx to compute the
    exact Frobenius rotation d and extract k.
    Returns (verified_k, frob_d) or (None, -1).
    """
    a_new = (a_new_hi << 64) | a_new_lo
    b_new = (b_new_hi << 64) | b_new_lo
    a_old = (a_old_hi << 64) | a_old_lo
    b_old = (b_old_hi << 64) | b_old_lo

    # d=0: naive formula (same Frobenius position)
    db0 = (b_old - b_new) % ORDER
    if db0 != 0:
        k0 = ((a_new - a_old) * pow(db0, ORDER - 2, ORDER)) % ORDER
        v = verify_solution(k0, proj)
        if v is not None:
            return v, 0

    # d=0, negation case: P_new = -P_old  (same x since -(x,y)=(x,x+y))
    db0_neg = (b_old + b_new) % ORDER
    if db0_neg != 0:
        da0_neg = (a_new + a_old) % ORDER
        k0_neg = ((ORDER - da0_neg) * pow(db0_neg, ORDER - 2, ORDER)) % ORDER
        v = verify_solution(k0_neg, proj)
        if v is not None:
            return v, 0

    # Compute Frobenius rotation: d = (frob_old - frob_new) % 113
    d = (frob_old - frob_new) % 113
    if d == 0:
        return None, -1  # Same frob, both +/- tried above

    # lambda^d
    lam_d = pow(FROBENIUS_LAMBDA, d, ORDER)
    sa_old = (lam_d * a_old) % ORDER  # scaled a_old
    sb_old = (lam_d * b_old) % ORDER  # scaled b_old

    # Case +: tau^d(P_old) = P_new
    db_pos = (b_new - sb_old) % ORDER
    if db_pos != 0:
        k_pos = ((sa_old - a_new) * pow(db_pos, ORDER - 2, ORDER)) % ORDER
        v = verify_solution(k_pos, proj)
        if v is not None:
            return v, d

    # Case -: tau^d(P_old) = -P_new
    db_neg = (sb_old + b_new) % ORDER
    if db_neg != 0:
        da_neg = (sa_old + a_new) % ORDER
        k_neg = ((ORDER - da_neg) * pow(db_neg, ORDER - 2, ORDER)) % ORDER
        v = verify_solution(k_neg, proj)
        if v is not None:
            return v, d

    # Try reverse direction: d' = 113 - d
    d2 = 113 - d
    lam_d2 = pow(FROBENIUS_LAMBDA, d2, ORDER)
    sa_new = (lam_d2 * a_new) % ORDER
    sb_new = (lam_d2 * b_new) % ORDER

    db_pos2 = (b_old - sb_new) % ORDER
    if db_pos2 != 0:
        k_pos2 = ((sa_new - a_old) * pow(db_pos2, ORDER - 2, ORDER)) % ORDER
        v = verify_solution(k_pos2, proj)
        if v is not None:
            return v, d2

    db_neg2 = (sb_new + b_old) % ORDER
    if db_neg2 != 0:
        da_neg2 = (sa_new + a_old) % ORDER
        k_neg2 = ((ORDER - da_neg2) * pow(db_neg2, ORDER - 2, ORDER)) % ORDER
        v = verify_solution(k_neg2, proj)
        if v is not None:
            return v, d2

    return None, -1

def generate_serial(k, proj):
    """Try to generate an Armadillo serial using keygen.exe"""
    import subprocess
    if not proj.basep:
        return None
    exe_dir = os.path.dirname(os.path.abspath(sys.executable if getattr(sys, 'frozen', False) else __file__))
    keygen_path = os.path.join(exe_dir, "tools", "keygen.exe")
    if not os.path.exists(keygen_path):
        keygen_path = os.path.join(exe_dir, "keygen.exe")
    if not os.path.exists(keygen_path):
        keygen_path = os.path.join(os.path.dirname(exe_dir), "build", "keygen.exe")
    if not os.path.exists(keygen_path):
        state.log("keygen.exe not found, skipping serial generation")
        return None
    try:
        basep_dec = str(int(proj.basep, 16))
        k_dec = str(k)
        cmd = [keygen_path, "--prvt", k_dec, "--basepoint-init", basep_dec,
               "--sym", "00000000", "--name", "CRACKED", "--json", "--quiet"]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if result.returncode == 0 and result.stdout.strip():
            data = json.loads(result.stdout.strip())
            return data.get("serial", None)
    except Exception as e:
        state.log(f"Keygen error: {e}")
    return None

def verify_solution(k, proj):
    """Verify k*G == Q using Python EC arithmetic (slow but correct)"""
    G = (int(proj.gx, 16), int(proj.gy, 16))
    Q = (int(proj.qx, 16), int(proj.qy, 16))
    kG = ec_mul(k, G)
    if kG and kG[0] == Q[0] and kG[1] == Q[1]:
        return k
    neg_k = (ORDER - k) % ORDER
    kG = ec_mul(neg_k, G)
    if kG and kG[0] == Q[0] and kG[1] == Q[1]:
        return neg_k
    return None

# ================================================================
# FastAPI Application
# ================================================================
app = FastAPI(title="Armadillo ECDLP Distributed Solver")

# Download info (computed at startup, auto-refreshed when ZIP changes)
_download_info = {"available": False, "path": "", "sha1": "", "size": 0, "filename": "ArmadilloSolver.zip", "version": "", "_mtime": 0}

def _init_download():
    """Find ArmadilloSolver.zip in download/ folder and compute SHA1 + version"""
    # PyInstaller: sys.executable is the .exe path; normal Python: __file__ is the .py path
    exe_dir = os.path.dirname(os.path.abspath(sys.executable if getattr(sys, 'frozen', False) else __file__))
    for d in [os.path.join(exe_dir, "download"), os.path.join(exe_dir, "..", "download")]:
        zp = os.path.join(d, "ArmadilloSolver.zip")
        if os.path.exists(zp):
            h = hashlib.sha1()
            with open(zp, "rb") as f:
                for chunk in iter(lambda: f.read(65536), b""):
                    h.update(chunk)
            _download_info["available"] = True
            _download_info["path"] = zp
            _download_info["sha1"] = h.hexdigest()
            _download_info["size"] = os.path.getsize(zp)
            _download_info["_mtime"] = os.path.getmtime(zp)
            # Read version from version.txt next to the ZIP
            ver_path = os.path.join(os.path.dirname(zp), "version.txt")
            if os.path.exists(ver_path):
                try:
                    with open(ver_path, "r", encoding="utf-8") as vf:
                        _download_info["version"] = vf.read().strip()
                except Exception:
                    pass
            return

def _refresh_download_if_needed():
    """Re-compute SHA1 if ZIP file was modified since last check"""
    if _download_info["available"] and _download_info["path"]:
        try:
            current_mtime = os.path.getmtime(_download_info["path"])
            if current_mtime != _download_info["_mtime"]:
                _init_download()
        except Exception:
            pass

_init_download()

@app.get("/download/ArmadilloSolver.zip")
async def download_agent():
    if not _download_info["available"]:
        return JSONResponse(status_code=404, content={"error": "Download not available"})
    return FileResponse(_download_info["path"], filename="ArmadilloSolver.zip",
                        media_type="application/zip")

@app.get("/api/download-info")
async def download_info():
    _refresh_download_if_needed()
    return {k: v for k, v in _download_info.items() if not k.startswith("_")}

@app.get("/", response_class=HTMLResponse)
async def dashboard():
    return DASHBOARD_HTML

@app.get("/admin/login", response_class=HTMLResponse)
async def login_page():
    return LOGIN_HTML

@app.post("/admin/login")
async def login(request: Request, response: Response):
    ip = request.client.host if request.client else "unknown"
    body = (await request.body()).decode()
    return await asyncio.to_thread(_login_sync, ip, body)

def _login_sync(ip, body):
    """Runs in thread pool -- blocking lock does NOT block event loop."""
    with state.lock:
        if not state.check_rate_limit(ip):
            remaining = state.login_window - (time.time() - state.login_attempts[ip][1])
            return HTMLResponse(LOGIN_HTML.replace(
                '<!--ERROR-->', f'<div class="error">RATE LIMITED -- Try again in {int(remaining)}s</div>'),
                status_code=429)
        state.record_login_attempt(ip)

    # Parse form data manually (avoids python-multipart dependency)
    form = parse_qs(body)
    password = form.get("password", [""])[0]
    if state.verify_password(password):
        token = state.create_session()
        resp = RedirectResponse(url="/admin", status_code=303)
        resp.set_cookie("admin_session", token, httponly=True, samesite="strict",
                        max_age=state.session_ttl)
        state.log(f"Admin login from {ip}")
        return resp
    else:
        return HTMLResponse(LOGIN_HTML.replace(
            '<!--ERROR-->', '<div class="error">INVALID PASSWORD</div>'),
            status_code=401)

@app.get("/admin/logout")
async def logout(request: Request):
    token = request.cookies.get("admin_session", "")
    if token in state.sessions:
        del state.sessions[token]
    resp = RedirectResponse(url="/admin/login", status_code=303)
    resp.delete_cookie("admin_session")
    return resp

@app.get("/admin", response_class=HTMLResponse)
async def admin_page(request: Request):
    token = request.cookies.get("admin_session", "")
    if not state.verify_session(token):
        return RedirectResponse(url="/admin/login", status_code=303)
    return ADMIN_HTML

@app.delete("/admin/api/worker/{wid}")
def admin_delete_worker(wid: str, request: Request):
    token = request.cookies.get("admin_session", "")
    if not state.verify_session(token):
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})
    with state.lock:
        w = state.workers.pop(wid, None)
        if not w:
            return JSONResponse(status_code=404, content={"error": "Worker not found"})
        state.leaderboard.pop(w.name, None)
        state.log(f"Admin removed worker: {w.name} (+ leaderboard)")
    return {"status": "ok", "removed": w.name}

@app.post("/admin/api/save")
def admin_force_save(request: Request):
    token = request.cookies.get("admin_session", "")
    if not state.verify_session(token):
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})
    t0 = time.time()
    save_state_background()
    elapsed = time.time() - t0
    state.log(f"Admin forced DP save ({elapsed:.1f}s)")
    return {"status": "ok", "elapsed_seconds": round(elapsed, 1)}

@app.post("/admin/api/set-total-iters")
def admin_set_total_iters(request: Request, value: int = 0):
    """Override project total_iters (for fixing accounting after restarts)."""
    token = request.cookies.get("admin_session", "")
    if not state.verify_session(token):
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})
    proj = state.active_project
    if not proj:
        return JSONResponse(status_code=400, content={"error": "No active project"})
    old = proj.total_iters
    with state.lock:
        proj.total_iters = value
    state.log(f"Admin set total_iters: {old:.3e} -> {value:.3e}")
    return {"status": "ok", "old_total_iters": old, "new_total_iters": value}

@app.get("/admin/api/min-agent-version")
def admin_get_min_version(request: Request):
    """Get current minimum agent version."""
    token = request.cookies.get("admin_session", "")
    if not state.verify_session(token):
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})
    return {"min_agent_version": MIN_AGENT_VERSION}

@app.post("/admin/api/min-agent-version")
def admin_set_min_version(request: Request, version: str = ""):
    """Set minimum agent version. Rejects agents below this version on next heartbeat."""
    global MIN_AGENT_VERSION
    token = request.cookies.get("admin_session", "")
    if not state.verify_session(token):
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})
    if not version or not all(c.isdigit() or c == '.' for c in version):
        return JSONResponse(status_code=400, content={"error": "Invalid version format (expected X.Y.Z)"})
    old = MIN_AGENT_VERSION
    MIN_AGENT_VERSION = version
    state.log(f"Admin set MIN_AGENT_VERSION: {old} -> {version}")
    return {"status": "ok", "old": old, "new": version}

@app.delete("/admin/api/workers/offline")
def admin_delete_offline_workers(request: Request):
    """Delete all workers that haven't sent a heartbeat in the last 2 minutes."""
    token = request.cookies.get("admin_session", "")
    if not state.verify_session(token):
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})
    cutoff = time.time() - 120  # 2 minutes
    removed = []
    with state.lock:
        for wid, w in list(state.workers.items()):
            if w.last_heartbeat < cutoff:
                removed.append(w.name)
                state.leaderboard.pop(w.name, None)
                del state.workers[wid]
    if removed:
        state.log(f"Admin bulk-removed {len(removed)} offline workers: {', '.join(removed[:10])}")
    return {"status": "ok", "removed": len(removed), "names": removed}

@app.get("/admin/api/collisions")
def admin_get_collisions(request: Request, count: int = 100):
    """Get last N collision details from the active project."""
    token = request.cookies.get("admin_session", "")
    if not state.verify_session(token):
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})
    proj = state.active_project
    if not proj:
        return JSONResponse(status_code=400, content={"error": "No active project"})
    count = min(count, 500)
    with state.lock:
        collisions = list(proj.collision_log)[-count:]
    resolved = sum(1 for c in collisions if c.get("resolved"))
    return {
        "total_collisions": proj.collisions,
        "log_entries": len(collisions),
        "resolved": resolved,
        "non_resolved": len(collisions) - resolved,
        "collisions": collisions
    }

@app.get("/admin/api/server-health")
def admin_server_health(request: Request):
    """Server health: CPU, RAM, disk, uptime, DP table stats."""
    token = request.cookies.get("admin_session", "")
    if not state.verify_session(token):
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})
    import shutil
    proj = state.active_project
    # RAM usage (approximate from DP table)
    dp_table_bytes = 0
    dp_fill = 0
    dp_cap = 0
    if proj and proj.dp_table:
        dp_cap = proj.dp_table.capacity
        dp_fill = proj.total_dp
        dp_table_bytes = dp_cap * 56  # 56 bytes per slot
    # Disk
    disk = shutil.disk_usage(state.data_dir)
    return {
        "workers_online": len(state.workers),
        "uptime_hours": round((time.time() - state._start_time) / 3600, 1) if hasattr(state, '_start_time') else 0,
        "dp_table_capacity": dp_cap,
        "dp_table_fill": dp_fill,
        "dp_table_fill_pct": round(dp_fill / dp_cap * 100, 2) if dp_cap else 0,
        "dp_table_ram_gb": round(dp_table_bytes / (1024**3), 1),
        "disk_total_gb": round(disk.total / (1024**3), 1),
        "disk_free_gb": round(disk.free / (1024**3), 1),
        "disk_used_pct": round((disk.total - disk.free) / disk.total * 100, 1),
        "leaderboard_entries": len(state.leaderboard),
        "activity_log_size": len(state.activity_log)
    }

@app.post("/admin/api/leaderboard/cleanup")
def admin_leaderboard_cleanup(request: Request):
    """Remove leaderboard entries that have no corresponding active worker."""
    token = request.cookies.get("admin_session", "")
    if not state.verify_session(token):
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})
    active_names = {w.name for w in state.workers.values()}
    removed = []
    with state.lock:
        for name in list(state.leaderboard.keys()):
            if name not in active_names:
                del state.leaderboard[name]
                removed.append(name)
    if removed:
        state.log(f"Admin leaderboard cleanup: removed {len(removed)} inactive entries")
    return {"status": "ok", "removed": len(removed), "names": removed, "kept": len(state.leaderboard)}

@app.get("/admin/api/dp-sample")
def admin_dp_sample(request: Request, count: int = 20):
    """Sample N recent DPs with full details for verification."""
    token = request.cookies.get("admin_session", "")
    if not state.verify_session(token):
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})
    count = min(count, 100)
    with state.lock:
        recent = list(state.recent_dps)[-count:]
    return {
        "count": len(recent),
        "total_dp": state.active_project.total_dp if state.active_project else 0,
        "dps": recent
    }

@app.post("/admin/api/workers/restart-counters")
def admin_restart_counters(request: Request):
    """Reset dp_sent and speed counters for all workers without disconnecting them."""
    token = request.cookies.get("admin_session", "")
    if not state.verify_session(token):
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})
    count = 0
    with state.lock:
        for w in state.workers.values():
            w.dp_sent = 0
            w.total_iters = 0
            w.total_resets = 0
            w.connected_at = time.time()
            w._first_heartbeat = True
            count += 1
    state.log(f"Admin reset counters for {count} workers")
    return {"status": "ok", "workers_reset": count}

@app.get("/admin/api/recent-dps")
def admin_recent_dps(request: Request, count: int = 200, format: str = "json"):
    """Export last N DPs from ring buffer. No disk I/O, instant response."""
    token = request.cookies.get("admin_session", "")
    if not state.verify_session(token):
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})
    count = min(count, 1000)
    with state.lock:
        recent = list(state.recent_dps)[-count:]
    if format == "hex":
        # Output same format as extract_200dp.ps1 for verify_200dp_local.py compatibility
        lines = []
        lines.append(f"RECENT_DPS: count={len(recent)}")
        for dp in recent:
            # Pack as 56-byte entry: cx_lo(8) cx_hi(8) a_lo(8) a_hi(8) b_lo(8) b_hi(8) frob(4) pad(4)
            entry = struct.pack('<QQQQQQII',
                dp["cx_lo"], dp["cx_hi"],
                dp["a_lo"], dp["a_hi"],
                dp["b_lo"], dp["b_hi"],
                dp["frob"], 0)
            lines.append(f"DP:{entry.hex()}")
        return PlainTextResponse("\n".join(lines))
    else:
        out = []
        for dp in recent:
            out.append({
                "cx": f"{dp['cx_hi']:016X}{dp['cx_lo']:016X}",
                "a": f"{dp['a_hi']:016X}{dp['a_lo']:016X}",
                "b": f"{dp['b_hi']:016X}{dp['b_lo']:016X}",
                "frob": dp["frob"],
                "worker": dp.get("worker", ""),
                "ts": dp.get("ts", 0)
            })
        return {"count": len(out), "dps": out}

@app.get("/api/status")
def get_status():
    with state.lock:
        proj = state.active_project
        workers_list = []
        now = time.time()
        total_speed = 0
        for w in state.workers.values():
            if now - w.last_heartbeat > 90:
                w.status = "offline"
            elif now - w.last_heartbeat > 45:
                w.status = "idle"
            workers_list.append({
                "id": w.id, "name": w.name, "gpu": w.gpu, "notes": w.notes,
                "version": w.version,
                "speed": w.speed, "dp_sent": w.dp_sent, "total_iters": w.total_iters,
                "total_resets": w.total_resets,
                "status": w.status, "connected_at": w.connected_at})
            if w.status == "active":
                total_speed += w.speed

        active_count = sum(1 for w in state.workers.values() if w.status == "active")

        # Efficiency based on ACTUAL DP arrival rate vs expected
        # Uses per-worker dp_sent/uptime (exact counts) instead of estimated total_iters
        now_t = time.time()
        actual_dp_rate = 0.0  # actual unique DPs accepted per second
        expected_dp_rate = 0.0  # expected DPs/s from fleet speed
        for w in state.workers.values():
            if w.status == "active":
                uptime = now_t - w.connected_at
                if uptime > 120:  # need >2min uptime for meaningful rate
                    actual_dp_rate += w.dp_sent / uptime
                    expected_dp_rate += w.speed / ITERS_PER_DP
        efficiency = (actual_dp_rate / expected_dp_rate * 100.0) if expected_dp_rate > 0 else 100.0

        # Progress based on EFFECTIVE iterations (unique DPs only)
        # Each unique DP represents ~ITERS_PER_DP unique steps in the group.
        effective_iters = len(proj.dp_table) * ITERS_PER_DP if proj else 0

        # Probability: birthday bound P = 1 - exp(-T^2 / (2*N_EFF))
        prob = 0.0
        progress = 0.0
        eta_seconds = None
        expected = math.sqrt(math.pi * float(N_EFF) / 2.0) if N_EFF > 0 else 0
        if effective_iters > 0 and N_EFF > 0:
            exponent = -(float(effective_iters) ** 2) / (2.0 * float(N_EFF))
            prob = 1.0 - math.exp(max(exponent, -500))
            progress = (float(effective_iters) / expected * 100.0) if expected > 0 else 0
        # ETA: based on actual DP arrival rate (most reliable metric)
        if actual_dp_rate > 0 and proj and not proj.solution:
            unique_dp = len(proj.dp_table)
            expected_dp_total = expected / ITERS_PER_DP  # birthday bound in DP count
            remaining_dp = max(0, expected_dp_total - unique_dp)
            eta_seconds = remaining_dp / actual_dp_rate
        effective_speed = actual_dp_rate * ITERS_PER_DP  # effective iters/s from real DP rate

        # Projects queue
        queue = [p.to_dict() for p in state.projects]

        # Leaderboard (sorted by total_iters descending)
        lb = sorted(state.leaderboard.items(), key=lambda x: x[1]["total_iters"], reverse=True)
        leaderboard = [{"rank": i+1, "name": n, **d} for i, (n, d) in enumerate(lb)]

        return {
            "project": proj.to_dict() if proj else None,
            "workers": workers_list,
            "total_speed": total_speed,
            "effective_speed": effective_speed,
            "active_workers": active_count,
            "probability": round(prob * 100, 2),
            "progress": round(progress, 2),
            "eta_seconds": eta_seconds,
            "efficiency": round(efficiency, 1),
            "effective_iters": effective_iters,
            "unique_dp": len(proj.dp_table) if proj else 0,
            "dp_rate": round(actual_dp_rate, 1),
            "expected_dp_rate": round(expected_dp_rate, 1),
            "table_fill": round(len(proj.dp_table) / proj.dp_table._capacity * 100, 2) if proj else 0,
            "projects_queue": queue,
            "leaderboard": leaderboard,
            "activity": list(state.activity_log)[:30],
        }

@app.get("/api/job")
def get_job():
    with state.lock:
        proj = state.active_project
        if not proj:
            return JSONResponse(status_code=404, content={"error": "No active project"})
        result = {
            "project_id": proj.id, "codename": proj.codename,
            "gx": proj.gx, "gy": proj.gy, "qx": proj.qx, "qy": proj.qy,
            "dp_bits": proj.dp_bits,
            "walk_table": base64.b64encode(proj.walk_table).decode() if proj.walk_table else None,
            "solved": proj.solution is not None,
        }
        if proj.solution is not None:
            result["solution"] = f"0x{proj.solution:0>34X}"
        return result

@app.post("/api/job/walk-table")
async def upload_walk_table(request: Request):
    body = await request.body()
    return await asyncio.to_thread(_upload_walk_table_sync, body)

def _upload_walk_table_sync(body):
    """Runs in thread pool -- blocking lock does NOT block event loop.
    ROCK SOLID walk table protection:
    - Reject if walk table already exists (even across restarts)
    - Reject if stored hash exists but walk table file was lost (prevents silent regeneration)
    - Compute and store SHA256 hash permanently
    """
    with state.lock:
        proj = state.active_project
        if not proj:
            return JSONResponse(status_code=404, content={"error": "No active project"})
        # PROTECTION 1: walk table already loaded in memory
        if proj.walk_table is not None:
            state.log(f"Walk table upload REJECTED (already set, hash={proj.walk_table_hash[:16] if proj.walk_table_hash else '?'})")
            return {"status": "already_set", "size": len(proj.walk_table),
                    "hash": proj.walk_table_hash}
        # PROTECTION 2: walk table was lost but hash is known — DO NOT accept new one
        if proj.walk_table_hash is not None:
            new_hash = hashlib.sha256(bytes(body)).hexdigest()
            if new_hash != proj.walk_table_hash:
                state.log(f"[CRITICAL] Walk table upload BLOCKED — hash mismatch!")
                state.log(f"  Stored hash: {proj.walk_table_hash}")
                state.log(f"  Upload hash: {new_hash}")
                state.log(f"  This would corrupt {proj.total_dp:,} existing DPs!")
                return JSONResponse(status_code=409, content={
                    "error": "Walk table hash mismatch — original walk table was lost. "
                             "Clear DP table before using a new walk table.",
                    "stored_hash": proj.walk_table_hash,
                    "upload_hash": new_hash})
        # PROTECTION 3: size check
        if len(body) != 2048:
            return JSONResponse(status_code=400,
                content={"error": f"Expected 2048 bytes, got {len(body)}"})
        # Accept walk table
        proj.walk_table = bytes(body)
        proj.walk_table_hash = hashlib.sha256(proj.walk_table).hexdigest()
        # Save immediately with project-named file
        try:
            wt_path = os.path.join(state.data_dir, f"walk_{proj.codename}_{proj.id}.bin")
            with open(wt_path, "wb") as f:
                f.write(proj.walk_table)
            state.log(f"Walk table SET for {proj.codename} ({len(body)} bytes, hash={proj.walk_table_hash[:16]}...)")
            state.log(f"  Saved to: {os.path.basename(wt_path)}")
        except Exception as e:
            state.log(f"Walk table uploaded but save failed: {e}")
        # Force metadata save to persist the hash
        save_state(save_dp=False)
        return {"status": "ok", "size": len(proj.walk_table),
                "hash": proj.walk_table_hash}

@app.post("/api/register")
async def register_worker(request: Request):
    raw = await request.body()
    return await asyncio.to_thread(_register_sync, raw)

def _register_sync(raw):
    """Runs in thread pool -- blocking lock does NOT block event loop."""
    if not has_active_project():
        return JSONResponse(status_code=503,
            content={"error": "No active project. Server idle — not accepting agents."})
    data = json.loads(raw.decode("utf-8", errors="replace"))
    with state.lock:
        name = str(data.get("name", "Anonymous"))[:64]
        gpu = str(data.get("gpu", "Unknown"))[:128]
        notes = str(data.get("notes", ""))[:256]
        version = str(data.get("version", ""))[:16]

        # Reject agents if no active project
        if not state.active_project:
            return JSONResponse(status_code=503,
                content={"error": "No active project. Server is idle — not accepting workers."})

        # Reject agents below minimum version
        if not version_ok(version):
            return JSONResponse(status_code=426,
                content={"error": f"Agent version {version} is too old. Minimum required: {MIN_AGENT_VERSION}. Please update."})

        # Check if a worker with the same name already exists â†’ reuse it
        existing_id = None
        for wid, w in state.workers.items():
            if w.name == name:
                existing_id = wid
                break

        if existing_id:
            # Reconnecting worker: update in-place, reset rate-tracking stats
            # CRITICAL: dp_sent MUST be reset when connected_at is reset,
            # otherwise dp_rate = dp_sent/uptime is inflated (dp_sent from
            # all sessions divided by uptime of last session only).
            w = state.workers[existing_id]
            w.gpu = gpu
            w.notes = notes
            w.version = version
            w.last_heartbeat = time.time()
            w.last_speed_heartbeat = 0.0  # reset so first heartbeat establishes baseline
            w.connected_at = time.time()
            w.status = "active"
            w.speed = 0.0
            w.dp_sent = 0  # Reset to match new connected_at baseline
            worker_id = existing_id
            state.log(f"{name} reconnected ({gpu})")
        else:
            # New worker
            worker_id = str(uuid.uuid4())[:8]
            w = Worker(worker_id, name, gpu, notes, version)
            state.workers[worker_id] = w
            state.log(f"{name} connected ({gpu})")

        if name not in state.leaderboard:
            state.leaderboard[name] = {"total_iters": 0, "total_dp": 0, "sessions": 0}
        state.leaderboard[name]["sessions"] += 1
    return {"worker_id": worker_id}

@app.post("/api/heartbeat")
async def worker_heartbeat(request: Request):
    raw = await request.body()
    return await asyncio.to_thread(_heartbeat_sync, raw)

def _heartbeat_sync(raw):
    """Runs in thread pool -- blocking lock does NOT block event loop."""
    if not has_active_project():
        return JSONResponse(status_code=503,
            content={"error": "No active project. Server idle — disconnect."})
    data = json.loads(raw.decode("utf-8", errors="replace"))
    wid = data.get("worker_id", "")
    with state.lock:
        w = state.workers.get(wid)
        if not w:
            return JSONResponse(status_code=404, content={"error": "Unknown worker"})
        # Kick agents with old versions
        if not version_ok(w.version):
            pass  # silent kick
            del state.workers[wid]
            return JSONResponse(status_code=426,
                content={"error": f"Agent version {w.version} is too old. Update to {MIN_AGENT_VERSION}+."})
        old_iters = w.total_iters
        reported_iters = data.get("total_iters", 0)
        now = time.time()

        # First heartbeat after registration: set baseline, delta=0.
        # This prevents double-counting after server restart: the worker's
        # cumulative iters were already included in proj.total_iters (from
        # projects.json). Without this, all pre-restart iters get re-added.
        if w._first_heartbeat:
            w._first_heartbeat = False
            w.total_iters = reported_iters  # baseline: no delta
            w.last_speed_heartbeat = now
            w.last_heartbeat = now
            w.status = "active"
            w.speed = data.get("speed", 0)  # bootstrap speed from agent
            proj_id = state.active_project.id if state.active_project else None
            solved = state.active_project.solution is not None if state.active_project else False
            return {"status": "ok", "project_id": proj_id, "solved": solved}

        # Use dedicated speed timestamp (not affected by DP submissions)
        speed_delta = now - w.last_speed_heartbeat if w.last_speed_heartbeat > 0 else 0.0

        # Compute speed from server-side delta (honest, not cumulative average)
        if reported_iters > old_iters and speed_delta > 1.0:
            instant_speed = (reported_iters - old_iters) / speed_delta
            if w.speed > 0:
                # EMA smoothing (alpha=0.15 -> stable, ~5min convergence)
                w.speed = 0.15 * instant_speed + 0.85 * w.speed
            else:
                # First valid delta measurement after connect/reconnect
                w.speed = instant_speed
        elif reported_iters < old_iters:
            # Agent reconnected (iters reset to 0) -- use agent-reported as bootstrap
            w.speed = data.get("speed", 0)
        # else: no change (tiny time window or no new iters) -- keep previous speed

        w.total_iters = reported_iters
        w.total_resets = data.get("total_resets", 0)
        w.last_speed_heartbeat = now  # only updated in heartbeat, not DP handler
        w.last_heartbeat = now
        w.status = "active"
        # Update project total iters
        proj = state.active_project
        if proj:
            iters_delta = max(0, w.total_iters - old_iters)
            proj.total_iters += iters_delta
            state.update_leaderboard(w.name, iters_delta, 0)
        proj_id = proj.id if proj else None
        solved = proj.solution is not None if proj else False
    return {"status": "ok", "project_id": proj_id, "solved": solved}

@app.post("/api/dp")
async def submit_dp(request: Request):
    raw = await request.body()
    return await asyncio.to_thread(_submit_dp_sync, raw)

def _submit_dp_sync(raw):
    """Runs in thread pool -- blocking lock does NOT block event loop."""
    if not has_active_project():
        return JSONResponse(status_code=503,
            content={"error": "No active project. Server idle — not accepting DPs."})
    data = json.loads(raw.decode("utf-8", errors="replace"))
    wid = data.get("worker_id", "")
    dps = data.get("dps", [])
    proj_id = data.get("project_id", "")

    accepted = 0
    solution_hex = None

    with state.lock:
        proj = state.active_project
        if not proj or proj.id != proj_id:
            return JSONResponse(status_code=409,
                content={"error": "Project changed", "project_id": proj.id if proj else None})
        w = state.workers.get(wid)
        if w and not version_ok(w.version):
            del state.workers[wid]
            return JSONResponse(status_code=426,
                content={"error": f"Agent version {w.version} is too old. Update to {MIN_AGENT_VERSION}+."})

        for dp in dps:
            try:
                cx_hi = int(dp["cx_hi"], 16)
                cx_lo = int(dp["cx_lo"], 16)
                a_hi = int(dp["a_hi"], 16)
                a_lo = int(dp["a_lo"], 16)
                b_hi = int(dp["b_hi"], 16)
                b_lo = int(dp["b_lo"], 16)
                frob = dp.get("frob", 0)
            except (KeyError, ValueError, TypeError):
                continue  # Skip malformed DP entry, process rest of batch

            # Sample validation: verify 1 in N DPs mathematically (GEMINI-001)
            # DISABLED: spawns threads doing ec_mul in Python (~2s each), causes
            # CPU contention and progressive slowdown under high DP load.
            # TODO: re-enable with async queue or C extension for EC math.
            # if accepted % DP_VALIDATION_SAMPLE_RATE == 0 and wid:
            #     _schedule_dp_validation(wid, cx_hi, cx_lo, a_hi, a_lo, b_hi, b_lo, frob, proj)

            # Save to recent DPs ring buffer (O(1), GIL-safe, zero perf impact)
            state.recent_dps.append({
                "cx_hi": cx_hi, "cx_lo": cx_lo,
                "a_hi": a_hi, "a_lo": a_lo,
                "b_hi": b_hi, "b_lo": b_lo,
                "frob": frob, "worker": w.name if w else wid[:8],
                "ts": time.time()
            })

            # Single-probe lookup+insert (find returns slot offset + existing entry)
            base, existing = proj.dp_table.find(cx_hi, cx_lo)
            if existing is not None:
                proj.total_dp += 1
                accepted += 1
                if (existing["a_hi"] != a_hi or existing["a_lo"] != a_lo or
                    existing["b_hi"] != b_hi or existing["b_lo"] != b_lo):
                    proj.collisions += 1
                    frob_old = existing.get("frob", 0)
                    who = w.name if w else wid[:8]
                    proj.collision_log.append({
                        "n": proj.collisions, "worker": who, "time": time.time(),
                        "frob_new": frob, "frob_old": frob_old,
                        "cx": f"{cx_hi:016x}{cx_lo:016x}",
                        "resolved": False,
                        "new_a": f"{a_hi:016x}{a_lo:016x}",
                        "new_b": f"{b_hi:016x}{b_lo:016x}",
                        "old_a": f"{existing['a_hi']:016x}{existing['a_lo']:016x}",
                        "old_b": f"{existing['b_hi']:016x}{existing['b_lo']:016x}",
                    })
                    state.log(f"Collision #{proj.collisions} from {who}! frob_new={frob}, frob_old={frob_old}, verifying...")
                    # --- DIAGNOSTIC: verify BOTH DPs independently ---
                    try:
                        G_pt = (int(proj.gx, 16), int(proj.gy, 16))
                        Q_pt = (int(proj.qx, 16), int(proj.qy, 16))
                        stored_cx = (cx_hi << 64) | cx_lo
                        # Verify NEW DP: a_new*G + b_new*Q
                        a_new_full = (a_hi << 64) | a_lo
                        b_new_full = (b_hi << 64) | b_lo
                        P_new = ec_add(ec_mul(a_new_full, G_pt), ec_mul(b_new_full, Q_pt))
                        cx_new_ok = P_new is not None and ec_canon_x(P_new[0]) == stored_cx
                        # Verify OLD DP: a_old*G + b_old*Q
                        a_old_full = (existing["a_hi"] << 64) | existing["a_lo"]
                        b_old_full = (existing["b_hi"] << 64) | existing["b_lo"]
                        P_old = ec_add(ec_mul(a_old_full, G_pt), ec_mul(b_old_full, Q_pt))
                        cx_old_ok = P_old is not None and ec_canon_x(P_old[0]) == stored_cx
                        # Log both
                        state.log(f"  DIAG: NEW DP verify={cx_new_ok} (a={a_new_full:034X}, b={b_new_full:034X})")
                        state.log(f"  DIAG: OLD DP verify={cx_old_ok} (a={a_old_full:034X}, b={b_old_full:034X})")
                        if P_new and P_old:
                            state.log(f"  DIAG: P_new.x={P_new[0]:034X} P_old.x={P_old[0]:034X} same={P_new[0]==P_old[0]}")
                        # Also log the k computation
                        da = (a_new_full - a_old_full) % ORDER
                        db = (b_old_full - b_new_full) % ORDER
                        state.log(f"  DIAG: da={da:034X} db={db:034X} db==0:{db==0}")
                        if db != 0:
                            k0 = (da * pow(db, ORDER - 2, ORDER)) % ORDER
                            state.log(f"  DIAG: k0={k0:034X}")
                            kG = ec_mul(k0, G_pt)
                            state.log(f"  DIAG: k0*G={'None' if kG is None else f'({kG[0]:034X},{kG[1]:034X})'}")
                            state.log(f"  DIAG: Q   =({Q_pt[0]:034X},{Q_pt[1]:034X})")
                            state.log(f"  DIAG: k0*G==Q: {kG is not None and kG[0]==Q_pt[0] and kG[1]==Q_pt[1]}")
                    except Exception as diag_e:
                        state.log(f"  DIAG ERROR: {diag_e}")
                    # --- END DIAGNOSTIC ---
                    verified, frob_d = try_solve_collision_frobenius(
                        a_hi, a_lo, b_hi, b_lo,
                        existing["a_hi"], existing["a_lo"],
                        existing["b_hi"], existing["b_lo"],
                        frob, frob_old, proj)
                    if verified is not None:
                        if proj.collision_log:
                            proj.collision_log[-1]["resolved"] = True
                        proj.solution = verified
                        proj.solved_at = time.time()
                        proj.status = "solved"
                        solution_hex = f"0x{verified:0>34X}"
                        state.log(f"*** SOLUTION FOUND: {solution_hex} (frob_d={frob_d}) by {who} ***")
                        state.log(f"Project '{proj.codename}' SOLVED!")
                        serial = generate_serial(verified, proj)
                        if serial:
                            proj.serial = serial
                            state.log(f"*** SERIAL: {serial} ***")
                        save_state()
                        # Disconnect all workers — project is solved
                        n_disconnected = len(state.workers)
                        state.workers.clear()
                        state.log(f"All {n_disconnected} workers disconnected (project solved)")
                        state.activate_next()
                    else:
                        state.log(f"Collision #{proj.collisions} from {who} (no valid solution, frob_d tried)")
            else:
                try:
                    proj.dp_table.insert_at(base, cx_hi, cx_lo, a_hi, a_lo, b_hi, b_lo, frob)
                    proj.total_dp += 1
                    accepted += 1
                except RuntimeError as e:
                    if not hasattr(state, '_ht_full_logged'):
                        state.log(f"[CRITICAL] Hash table full: {e}")
                        state._ht_full_logged = True

        if w:
            w.dp_sent += accepted
            w.last_heartbeat = time.time()
            state.update_leaderboard(w.name, 0, accepted)
        # DP log disabled -- floods activity feed with 28 workers Ã— every 10s
        # if accepted > 10:
        #     state.log(f"{w.name if w else '?'}: +{accepted} DPs")

    result = {"accepted": accepted, "total_dp": proj.total_dp if proj else 0,
              "solved": proj.solution is not None if proj else False,
              "project_id": proj.id if proj else None}
    if solution_hex:
        result["solution"] = solution_hex
        if proj and proj.serial:
            result["serial"] = proj.serial
    return result

@app.post("/api/projects")
async def create_project(request: Request):
    token = request.cookies.get("admin_session", "")
    if not state.verify_session(token):
        return JSONResponse(status_code=403, content={"error": "Authentication required"})
    data = await request.json()
    return await asyncio.to_thread(_create_project_sync, data)

def _create_project_sync(data):
    """Runs in thread pool -- blocking lock does NOT block event loop."""
    with state.lock:
        p = Project(
            codename=data.get("codename", f"PROJECT_{len(state.projects)}"),
            target=data.get("target", "Unknown"),
            gx=data["gx"], gy=data["gy"], qx=data["qx"], qy=data["qy"],
            dp_bits=data.get("dp_bits", 25),
            description=data.get("description", ""),
            basep=data.get("basep", ""))
        if not state.active_project:
            p.status = "active"
            p.started_at = time.time()
        state.projects.append(p)
        state.log(f"Project '{p.codename}' created ({p.status})")
        save_state(save_dp=False)
    return p.to_dict()

@app.patch("/admin/api/project/{pid}")
async def admin_edit_project(pid: str, request: Request):
    token = request.cookies.get("admin_session", "")
    if not state.verify_session(token):
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})
    data = await request.json()
    return await asyncio.to_thread(_edit_project_sync, pid, data)

def _edit_project_sync(pid, data):
    """Runs in thread pool -- blocking lock does NOT block event loop."""
    with state.lock:
        proj = None
        for p in state.projects:
            if p.id == pid:
                proj = p
                break
        if not proj:
            return JSONResponse(status_code=404, content={"error": "Project not found"})
        # Update allowed fields
        if "codename" in data and data["codename"].strip():
            proj.codename = data["codename"].strip().upper()
        if "target" in data and data["target"].strip():
            proj.target = data["target"].strip()
        if "description" in data:
            proj.description = data["description"].strip()
        if "dp_bits" in data:
            proj.dp_bits = int(data["dp_bits"])
        state.log(f"Project '{proj.codename}' updated by admin")
        save_state(save_dp=False)
    return proj.to_dict()

@app.post("/admin/api/project/{pid}/reset")
def admin_reset_project(pid: str, request: Request):
    token = request.cookies.get("admin_session", "")
    if not state.verify_session(token):
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})
    with state.lock:
        proj = None
        for p in state.projects:
            if p.id == pid:
                proj = p
                break
        if not proj:
            return JSONResponse(status_code=404, content={"error": "Project not found"})
        old_dp = len(proj.dp_table)
        old_iters = proj.total_iters
        # Clear DP table and bump generation (invalidates any in-progress bg save)
        proj.dp_table.clear()
        proj._dp_generation += 1
        # Zero out counters
        proj.total_dp = 0
        proj.total_iters = 0
        proj.collisions = 0
        # Reset solution state
        proj.solution = None
        proj.serial = None
        proj.solved_at = None
        # Reset start time
        proj.started_at = time.time()
        # Re-activate if it was solved
        if proj.status == "solved":
            proj.status = "active"
        # Delete DP and walk binary files
        d = state.data_dir
        for prefix in ("dp_", "walk_"):
            fpath = os.path.join(d, f"{prefix}{proj.id}.bin")
            if os.path.exists(fpath):
                try:
                    os.remove(fpath)
                except Exception as e:
                    state.log(f"Failed to delete {prefix}{proj.id}.bin: {e}")
        # Reset all workers' session stats so they re-register fresh
        for w in state.workers.values():
            w.speed = 0.0
            w.dp_sent = 0
            w.total_iters = 0
            w.connected_at = time.time()
            w.status = "active"
        state.log(f"PROJECT RESET: '{proj.codename}' -- cleared {old_dp} DPs, {old_iters:.2e} iters")
        save_state(save_dp=False)  # DP table already cleared, file already deleted above
    return {"status": "ok", "project": proj.codename, "message": "Project reset successfully"}

@app.get("/api/projects")
def list_projects():
    with state.lock:
        return [p.to_dict() for p in state.projects]

@app.get("/api/leaderboard")
def get_leaderboard():
    with state.lock:
        lb = sorted(state.leaderboard.items(), key=lambda x: x[1]["total_iters"], reverse=True)
        return [{"rank": i+1, "name": n, **d} for i, (n, d) in enumerate(lb)]

@app.delete("/admin/api/leaderboard/{name:path}")
def delete_leaderboard_entry(name: str, session_id: str = Cookie(None)):
    """Remove a single entry from the historical leaderboard by name."""
    if not _check_admin(session_id):
        raise HTTPException(401, "Unauthorized")
    from urllib.parse import unquote
    name = unquote(name)
    with state.lock:
        if name in state.leaderboard:
            del state.leaderboard[name]
            state.log(f"Admin removed leaderboard entry: {name}")
            return {"status": "ok", "removed": name}
        # Try case-insensitive match
        for k in list(state.leaderboard.keys()):
            if k.lower() == name.lower():
                del state.leaderboard[k]
                state.log(f"Admin removed leaderboard entry: {k}")
                return {"status": "ok", "removed": k}
        return {"status": "not_found", "name": name, "available": list(state.leaderboard.keys())}

# ================================================================
# News API
# ================================================================
@app.get("/api/news")
def get_news():
    with state.lock:
        return list(state.news)

@app.post("/admin/api/news")
async def admin_create_news(request: Request):
    token = request.cookies.get("admin_session", "")
    if not state.verify_session(token):
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})
    data = await request.json()
    return await asyncio.to_thread(_create_news_sync, data)

def _create_news_sync(data):
    """Runs in thread pool -- blocking lock does NOT block event loop."""
    title = data.get("title", "").strip()
    content = data.get("content", "").strip()
    if not title:
        return JSONResponse(status_code=400, content={"error": "Title required"})
    with state.lock:
        post = {
            "id": secrets.token_hex(4),
            "timestamp": time.strftime("%Y-%m-%d %H:%M"),
            "title": title,
            "content": content,
            "pinned": bool(data.get("pinned", False))
        }
        state.news.insert(0, post)  # Newest first
        save_state(save_dp=False)
    return post

@app.patch("/admin/api/news/{nid}")
async def admin_edit_news(nid: str, request: Request):
    token = request.cookies.get("admin_session", "")
    if not state.verify_session(token):
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})
    data = await request.json()
    return await asyncio.to_thread(_edit_news_sync, nid, data)

def _edit_news_sync(nid, data):
    """Runs in thread pool -- blocking lock does NOT block event loop."""
    with state.lock:
        post = None
        for n in state.news:
            if n["id"] == nid:
                post = n
                break
        if not post:
            return JSONResponse(status_code=404, content={"error": "News post not found"})
        if "title" in data and data["title"].strip():
            post["title"] = data["title"].strip()
        if "content" in data:
            post["content"] = data["content"].strip()
        if "pinned" in data:
            post["pinned"] = bool(data["pinned"])
        save_state(save_dp=False)
    return post

@app.delete("/admin/api/news/{nid}")
def admin_delete_news(nid: str, request: Request):
    token = request.cookies.get("admin_session", "")
    if not state.verify_session(token):
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})
    with state.lock:
        idx = None
        for i, n in enumerate(state.news):
            if n["id"] == nid:
                idx = i
                break
        if idx is None:
            return JSONResponse(status_code=404, content={"error": "News post not found"})
        removed = state.news.pop(idx)
        save_state(save_dp=False)
    return {"status": "ok", "deleted": removed["title"]}

# ================================================================
# Chat API (public)
# ================================================================
@app.get("/api/chat")
def get_chat(after: str = ""):
    """Get chat messages. If 'after' is provided, return only messages after that ID."""
    with state.lock:
        msgs = list(state.chat)
    if after:
        idx = None
        for i, m in enumerate(msgs):
            if m["id"] == after:
                idx = i
                break
        if idx is not None:
            msgs = msgs[idx+1:]
    return msgs

@app.post("/api/chat")
async def post_chat(request: Request):
    data = await request.json()
    name = data.get("name", "").strip()[:32]
    message = data.get("message", "").strip()[:500]
    if not name or not message:
        return JSONResponse(status_code=400, content={"error": "name and message required"})
    # Rate limit: max 1 message per 3 seconds per IP
    ip = request.client.host if request.client else "unknown"
    with state.lock:
        now = time.time()
        last_chat_key = f"_chat_{ip}"
        last_time = getattr(state, '_chat_rate', {}).get(last_chat_key, 0)
        if now - last_time < 3:
            return JSONResponse(status_code=429, content={"error": "Too fast, wait a moment"})
        if not hasattr(state, '_chat_rate'):
            state._chat_rate = {}
        state._chat_rate[last_chat_key] = now
        msg = {
            "id": secrets.token_hex(4),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "name": name,
            "message": message,
            "likes": 0,
            "liked_by": []
        }
        state.chat.append(msg)
    return msg

@app.post("/api/chat/{mid}/like")
async def like_chat(mid: str, request: Request):
    ip = request.client.host if request.client else "unknown"
    with state.lock:
        for m in state.chat:
            if m["id"] == mid:
                if ip not in m.get("liked_by", []):
                    m["likes"] = m.get("likes", 0) + 1
                    if "liked_by" not in m:
                        m["liked_by"] = []
                    m["liked_by"].append(ip)
                    return {"status": "ok", "likes": m["likes"]}
                else:
                    return {"status": "already_liked", "likes": m["likes"]}
    return JSONResponse(status_code=404, content={"error": "Message not found"})

@app.delete("/admin/api/chat")
def admin_clear_chat(request: Request):
    token = request.cookies.get("admin_session", "")
    if not state.verify_session(token):
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})
    with state.lock:
        count = len(state.chat)
        state.chat.clear()
        save_state(save_dp=False)
    return {"status": "ok", "cleared": count}

@app.delete("/api/chat/{mid}")
async def delete_chat_message(mid: str):
    """Delete a single chat message by ID. Anyone can delete any message."""
    with state.lock:
        for i, m in enumerate(state.chat):
            if m["id"] == mid:
                state.chat.remove(m)
                return {"status": "ok", "deleted": mid}
    return JSONResponse(status_code=404, content={"error": "Message not found"})

# ================================================================
# Background Tasks
# ================================================================
def background_loop(save_interval=43200):
    last_save = time.time()
    print(f"[BG] DP checkpoint interval: {save_interval}s ({save_interval/3600:.1f}h)")
    while True:
        time.sleep(10)
        need_save = False
        with state.lock:
            now = time.time()
            for w in state.workers.values():
                if now - w.last_heartbeat > 90 and w.status != "offline":
                    w.status = "offline"
                    state.log(f"{w.name} disconnected")
            if now - last_save >= save_interval:
                need_save = True
        if need_save:
            save_state_background()
            last_save = time.time()

# ================================================================
# Dashboard HTML (Cyberpunk Theme)
# ================================================================
DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>ARMADILLO ECDLP // DISTRIBUTED ATTACK</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Share+Tech+Mono&display=swap" rel="stylesheet">
<style>
:root {
    --bg: #0a0a0f;
    --panel: #0d1117;
    --border: #1a3a2a;
    --text: #c9d1d9;
    --dim: #6e7681;
    --green: #00ff41;
    --cyan: #00d4ff;
    --magenta: #ff00ff;
    --amber: #ffb000;
    --red: #ff3333;
}
* { margin:0; padding:0; box-sizing:border-box; }
body {
    background: var(--bg);
    color: var(--text);
    font-family: 'Share Tech Mono', 'Courier New', monospace;
    min-height: 100vh;
}
canvas#matrix { position:fixed; top:0; left:0; width:100%; height:100%; z-index:0; opacity:0.06; pointer-events:none; }
.scanlines {
    position:fixed; top:0; left:0; width:100%; height:100%; z-index:9999; pointer-events:none;
    background: repeating-linear-gradient(transparent 0px, rgba(0,0,0,0.03) 1px, transparent 2px);
}
.container { max-width:1280px; margin:0 auto; padding:20px; position:relative; z-index:1; }

/* Header */
.header { text-align:center; padding:25px 0 20px; margin-bottom:25px; position:relative; }
.header h1 {
    font-size:2.4em; color:var(--green); letter-spacing:6px;
    text-shadow: 0 0 20px rgba(0,255,65,0.4), 0 0 40px rgba(0,255,65,0.2);
}
.header .subtitle { color:var(--cyan); font-size:0.85em; letter-spacing:3px; margin-top:5px; }
.header .community {
    margin-top:12px; font-size:0.8em;
}
.header .community a {
    color:var(--magenta); text-decoration:none;
    border-bottom:1px solid rgba(255,0,255,0.4);
    transition: all 0.3s;
}
.header .community a:hover { text-shadow:0 0 10px var(--magenta); }

/* Solution banner */
.solution-banner {
    display:none; background:linear-gradient(135deg, #0a1a00, #1a3300, #0a1a00);
    border:2px solid var(--green); border-radius:8px; padding:40px 30px;
    text-align:center; margin-bottom:25px;
    animation: glow-pulse 2s ease-in-out infinite, banner-slide-in 0.8s ease-out;
    position:relative; overflow:hidden;
}
.solution-banner::before {
    content:''; position:absolute; top:-50%; left:-50%; width:200%; height:200%;
    background:conic-gradient(from 0deg, transparent, rgba(0,255,65,0.1), transparent, rgba(255,176,0,0.1), transparent);
    animation: rotate-bg 6s linear infinite;
}
.solution-banner * { position:relative; z-index:1; }
.solution-banner .solved-title {
    color:var(--green); font-size:2.2em; letter-spacing:6px;
    text-shadow:0 0 30px rgba(0,255,65,0.5), 0 0 60px rgba(0,255,65,0.2);
    animation: text-flicker 3s ease-in-out infinite;
}
.solution-banner .solved-project { color:var(--cyan); font-size:0.9em; margin-top:8px; letter-spacing:2px; }
.solution-banner .solved-time { color:var(--dim); font-size:0.8em; margin-top:4px; }
.solution-banner .key {
    color:var(--amber); font-size:1.2em; margin-top:16px; word-break:break-all;
    background:rgba(0,0,0,0.4); padding:12px 20px; border-radius:4px; border:1px solid var(--amber);
    display:inline-block; text-shadow:0 0 10px rgba(255,176,0,0.4);
}
.solution-banner .serial-box {
    margin-top:16px; padding:12px 20px; background:rgba(0,255,65,0.05);
    border:1px dashed var(--green); border-radius:4px; display:inline-block;
}
.solution-banner .serial-label {
    color:var(--green); font-size:0.7em; letter-spacing:4px; margin-bottom:6px;
    text-shadow:0 0 10px rgba(0,255,65,0.3);
}
.solution-banner .serial-key {
    color:var(--green); font-size:1.1em; word-break:break-all;
    text-shadow:0 0 8px rgba(0,255,65,0.4); font-family:monospace; letter-spacing:1px;
}
.solution-banner .sep { border:none; border-top:1px solid var(--border); margin:20px 0; }
.podium { display:flex; justify-content:center; gap:30px; margin-top:15px; flex-wrap:wrap; }
.podium-entry { text-align:center; min-width:120px; }
.podium-rank { font-size:2em; }
.podium-name { color:var(--amber); font-size:1em; margin-top:4px; letter-spacing:1px; }
.podium-stats { color:var(--dim); font-size:0.7em; margin-top:2px; }
.podium-entry:nth-child(1) .podium-rank { font-size:2.8em; }
.podium-entry:nth-child(1) .podium-name { color:var(--green); font-size:1.2em; text-shadow:0 0 15px rgba(0,255,65,0.4); }
.participants { color:var(--dim); font-size:0.75em; margin-top:15px; letter-spacing:1px; }
.participants span { color:var(--cyan); }
@keyframes glow-pulse {
    0%,100% { box-shadow: 0 0 20px rgba(0,255,65,0.3), 0 0 40px rgba(255,176,0,0.1); }
    50% { box-shadow: 0 0 50px rgba(0,255,65,0.5), 0 0 80px rgba(255,176,0,0.2); }
}
@keyframes banner-slide-in {
    0% { opacity:0; transform:translateY(-30px) scale(0.95); }
    100% { opacity:1; transform:translateY(0) scale(1); }
}
@keyframes rotate-bg { 100% { transform:rotate(360deg); } }
@keyframes text-flicker {
    0%,100% { opacity:1; }
    92% { opacity:1; }
    93% { opacity:0.7; }
    94% { opacity:1; }
    96% { opacity:0.8; }
    97% { opacity:1; }
}

/* Panels */
.panel {
    background: var(--panel); border:1px solid var(--border); border-radius:4px;
    padding:20px; margin-bottom:20px;
}
.panel h2 {
    color:var(--cyan); font-size:0.8em; text-transform:uppercase;
    letter-spacing:2px; margin-bottom:15px; padding-bottom:8px;
    border-bottom:1px solid var(--border);
}

/* Project info */
.project-info { display:grid; grid-template-columns: 1fr 1fr; gap:10px; font-size:0.85em; }
.project-info .label { color:var(--dim); }
.project-info .value { color:var(--text); }
.project-codename {
    font-size:1.4em; color:var(--amber);
    text-shadow:0 0 10px rgba(255,176,0,0.3);
    letter-spacing:3px; margin-bottom:10px;
}

/* Stats grid */
.stats-grid {
    display:grid; grid-template-columns:repeat(auto-fit, minmax(180px, 1fr));
    gap:12px; margin-bottom:20px;
}
.stat-card {
    background:rgba(0,255,65,0.02); border:1px solid var(--border);
    border-radius:4px; padding:15px; text-align:center;
}
.stat-value {
    font-size:1.6em; color:var(--green);
    text-shadow:0 0 8px rgba(0,255,65,0.3);
}
.stat-label { color:var(--dim); font-size:0.7em; text-transform:uppercase; letter-spacing:1px; margin-top:4px; }

/* Progress */
.progress-wrap { background:#111; border-radius:4px; height:28px; overflow:hidden; position:relative; margin:12px 0; }
.progress-fill {
    height:100%; border-radius:4px; transition:width 0.8s ease;
    background:linear-gradient(90deg, var(--green), var(--cyan));
    box-shadow:0 0 15px rgba(0,255,65,0.3);
}
.progress-text {
    position:absolute; top:50%; left:50%; transform:translate(-50%,-50%);
    font-size:0.8em; color:#fff; text-shadow:1px 1px 2px #000;
}

/* News */
.news-item { border-left:3px solid var(--amber); padding:8px 12px; margin-bottom:10px; background:rgba(255,176,0,0.05); }
.news-item.pinned { border-left-color:var(--green); background:rgba(0,255,65,0.05); }
.news-title { color:var(--amber); font-weight:bold; font-size:0.95em; }
.news-item.pinned .news-title { color:var(--green); }
.news-title:before { content:'> '; }
.news-item.pinned .news-title:before { content:'[PINNED] > '; }
.news-date { color:var(--dim); font-size:0.75em; margin-left:8px; }
.news-body { color:#c0c0c0; font-size:0.85em; margin-top:4px; white-space:pre-wrap; }
/* Chat */
#chat-box { border:1px solid var(--border); border-radius:6px; padding:10px; margin-top:12px; max-height:300px; overflow-y:auto; background:rgba(0,0,0,0.2); }
.chat-msg { margin-bottom:6px; font-size:0.85em; line-height:1.4; }
.chat-name { color:var(--green); font-weight:bold; }
.chat-time { color:var(--dim); font-size:0.75em; margin-left:6px; }
.chat-text { color:#d0d0d0; margin-left:4px; }
.chat-likes { color:var(--amber); font-size:0.75em; margin-left:6px; cursor:pointer; user-select:none; }
.chat-likes:hover { color:#ffcc00; }
.chat-delete { color:#555; font-size:0.75em; margin-left:6px; cursor:pointer; user-select:none; opacity:0.4; }
.chat-delete:hover { color:#ff4444; opacity:1; }
#chat-input { display:flex; gap:6px; margin-top:8px; }
#chat-input input { background:var(--bg); border:1px solid var(--border); color:var(--fg); padding:4px 8px; border-radius:4px; font-family:inherit; font-size:0.85em; }
#chat-input input:focus { border-color:var(--green); outline:none; }
#chat-name { width:100px; }
#chat-msg { flex:1; }
#chat-send { background:var(--green); color:#000; border:none; padding:4px 12px; border-radius:4px; cursor:pointer; font-weight:bold; font-size:0.85em; }
#chat-send:hover { background:#00ff65; }

/* Tables */
table { width:100%; border-collapse:collapse; }
th {
    text-align:left; color:var(--cyan); font-size:0.7em; text-transform:uppercase;
    letter-spacing:1px; padding:10px 8px; border-bottom:1px solid var(--border);
}
td { padding:8px; border-bottom:1px solid rgba(26,58,42,0.3); font-size:0.85em; }
tr:hover { background:rgba(0,255,65,0.02); }

/* Status dots */
.dot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:6px; vertical-align:middle; }
.dot.active { background:var(--green); box-shadow:0 0 6px var(--green); animation:blink 2s ease-in-out infinite; }
.dot.idle { background:var(--amber); }
.dot.offline { background:var(--red); opacity:0.6; }
@keyframes blink { 0%,100%{opacity:1;} 50%{opacity:0.3;} }

/* Activity log */
.activity-log { max-height:250px; overflow-y:auto; font-size:0.8em; }
.activity-log .entry { padding:3px 0; color:var(--dim); border-bottom:1px solid rgba(26,58,42,0.15); }
.activity-log .entry:first-child { color:var(--green); }

/* Leaderboard */
.lb-rank { color:var(--amber); font-weight:bold; }
.lb-rank.gold { color:#ffd700; text-shadow:0 0 6px rgba(255,215,0,0.5); }
.lb-rank.silver { color:#c0c0c0; }
.lb-rank.bronze { color:#cd7f32; }

/* Queue */
.queue-item { padding:8px 12px; border-left:3px solid var(--dim); margin-bottom:6px; font-size:0.85em; }
.queue-item.active { border-color:var(--green); background:rgba(0,255,65,0.03); }
.queue-item.solved { border-color:var(--amber); }
.queue-item.queued { border-color:var(--dim); }
.queue-status { font-size:0.75em; text-transform:uppercase; letter-spacing:1px; }
.queue-status.active { color:var(--green); }
.queue-status.solved { color:var(--amber); }
.queue-status.queued { color:var(--dim); }

/* Two-column layout */
.two-col { display:grid; grid-template-columns:1fr 1fr; gap:20px; }
@media (max-width:800px) { .two-col { grid-template-columns:1fr; } .stats-grid { grid-template-columns:repeat(2,1fr); } }

/* Download bar */
.download-bar {
    display:flex; align-items:center; justify-content:space-between;
    background:rgba(0,255,65,0.05); border:1px solid var(--green);
    border-radius:6px; padding:10px 18px; margin-bottom:20px; flex-wrap:wrap; gap:8px;
}
.dl-left { display:flex; align-items:center; gap:10px; flex-wrap:wrap; }
.dl-cta { color:var(--amber); font-size:0.85em; letter-spacing:1px; }
.dl-icon { font-size:1.3em; color:var(--green); }
.dl-link {
    color:var(--green); font-weight:bold; text-decoration:none; font-size:1em;
    letter-spacing:1px; transition:text-shadow 0.2s;
}
.dl-link:hover { text-shadow:0 0 12px rgba(0,255,65,0.6); text-decoration:underline; }
.dl-size { color:var(--dim); font-size:0.8em; }
.dl-right { display:flex; align-items:center; gap:6px; }
.dl-sha-label { color:var(--dim); font-size:0.7em; letter-spacing:1px; }
.dl-sha { color:var(--cyan); font-size:0.72em; background:rgba(0,0,0,0.3); padding:2px 8px; border-radius:3px; user-select:all; }
@media (max-width:600px) { .download-bar { flex-direction:column; align-items:flex-start; } }

/* Footer */
.footer { text-align:center; color:var(--dim); font-size:0.65em; padding:25px 0 10px; }
.footer a { color:var(--magenta); text-decoration:none; }

/* Scrollbar */
::-webkit-scrollbar { width:5px; }
::-webkit-scrollbar-track { background:var(--bg); }
::-webkit-scrollbar-thumb { background:var(--border); border-radius:3px; }
::-webkit-scrollbar-thumb:hover { background:var(--green); }
</style>
</head>
<body>
<canvas id="matrix"></canvas>
<div class="scanlines"></div>
<div class="container">

<div class="solution-banner" id="solution-banner">
    <div class="solved-title">/// CRACKED ///</div>
    <div class="solved-project" id="solved-project"></div>
    <div class="solved-time" id="solved-time"></div>
    <div class="key" id="solution-key"></div>
    <div class="serial-box" id="serial-box" style="display:none">
        <div class="serial-label">FORGED SERIAL</div>
        <div class="serial-key" id="serial-key"></div>
    </div>
    <hr class="sep">
    <div class="podium" id="podium"></div>
    <div class="participants" id="participants"></div>
</div>

<div class="header">
    <h1>ARMADILLO // ECDLP</h1>
    <div class="subtitle">DISTRIBUTED ATTACK PLATFORM &mdash; v""" + SERVER_VERSION + r"""</div>
</div>

<div class="download-bar" id="download-bar" style="display:none">
    <div class="dl-left">
        <span class="dl-cta">Got an NVIDIA GPU? Join the battle, download the solver!</span>
        <span class="dl-icon">&#x2B07;</span>
        <a href="/download/ArmadilloSolver.zip" class="dl-link" id="dl-link">ArmadilloSolver.zip</a>
        <span class="dl-size" id="dl-size"></span>
    </div>
    <div class="dl-right">
        <span class="dl-sha-label">SHA1:</span>
        <code class="dl-sha" id="dl-sha"></code>
    </div>
</div>

<div class="panel" id="news-panel" style="display:none">
    <h2>// News</h2>
    <div id="news-list"></div>
</div>

<div class="panel" id="chat-panel">
    <h2>// Chat</h2>
    <div id="chat-box"><span style="color:var(--dim)">Loading...</span></div>
    <div id="chat-input">
        <input type="text" id="chat-name" placeholder="Your name" maxlength="32">
        <input type="text" id="chat-msg" placeholder="Type a message..." maxlength="500">
        <button id="chat-send" onclick="sendChat()">Send</button>
    </div>
</div>

<div class="panel" id="project-panel">
    <h2>// Active Target</h2>
    <div id="project-info"><span style="color:var(--dim)">Loading...</span></div>
</div>

<div class="stats-grid">
    <div class="stat-card"><div class="stat-value" id="s-speed">--</div><div class="stat-label">Fleet Speed</div></div>
    <div class="stat-card"><div class="stat-value" id="s-dprate">--</div><div class="stat-label">DP/s (actual)</div></div>
    <div class="stat-card"><div class="stat-value" id="s-dp">0</div><div class="stat-label">Unique DPs</div></div>
    <div class="stat-card"><div class="stat-value" id="s-eff">--</div><div class="stat-label">Efficiency</div></div>
    <div class="stat-card"><div class="stat-value" id="s-eta-card">--</div><div class="stat-label">ETA</div></div>
    <div class="stat-card"><div class="stat-value" id="s-coll">0</div><div class="stat-label">Collisions</div></div>
    <div class="stat-card"><div class="stat-value" id="s-agents">0</div><div class="stat-label">Active Agents</div></div>
    <div class="stat-card"><div class="stat-value" id="s-fill">--</div><div class="stat-label">Table Fill</div></div>
</div>

<div class="panel">
    <h2>// Progress</h2>
    <div class="progress-wrap"><div class="progress-fill" id="pbar" style="width:0%"></div><div class="progress-text" id="ppct">0.0%</div></div>
    <div style="display:flex;justify-content:space-between;font-size:0.8em;color:var(--dim)">
        <span>ETA: <span id="s-eta" style="color:var(--amber)">--</span></span>
        <span>Uptime: <span id="s-uptime" style="color:var(--cyan)">--</span></span>
    </div>
</div>

<div class="panel">
    <h2>// Connected Agents</h2>
    <table><thead><tr><th>Agent</th><th>GPU</th><th>Speed</th><th>DPs</th><th>Ver</th><th>Notes</th></tr></thead>
    <tbody id="workers-tb"><tr><td colspan="6" style="text-align:center;color:var(--dim)">Waiting for agents...</td></tr></tbody></table>
</div>

<div class="two-col">
    <div class="panel">
        <h2>// Leaderboard</h2>
        <table><thead><tr><th>#</th><th>Agent</th><th>Iterations</th><th>DPs</th></tr></thead>
        <tbody id="lb-tb"><tr><td colspan="4" style="text-align:center;color:var(--dim)">No data yet</td></tr></tbody></table>
    </div>
    <div class="panel">
        <h2>// Project Queue</h2>
        <div id="queue-list"><span style="color:var(--dim)">No projects</span></div>
    </div>
</div>

<div class="panel">
    <h2>// Activity Log</h2>
    <div class="activity-log" id="act-log"><div class="entry">> System ready</div></div>
</div>

<div class="footer">
    ARMADILLO ECDLP SOLVER<br>
    Shout-out to our friends at <a href="https://forum.exetools.com" target="_blank">forum.exetools.com</a> &#x1F9BE;
</div>

</div>
<script>
const NEFF = 2.2976e31;
const canvas = document.getElementById('matrix');
const ctx = canvas.getContext('2d');
function resizeCanvas() { canvas.width = window.innerWidth; canvas.height = window.innerHeight; }
resizeCanvas(); window.addEventListener('resize', resizeCanvas);
const cols = Math.floor(canvas.width / 14);
const drops = Array(cols).fill(0);
const chars = '01ECDLP';
let matrixSolved = false;
function drawMatrix() {
    ctx.fillStyle = 'rgba(10,10,15,0.05)';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = matrixSolved ? '#ffb000' : '#00ff41';
    ctx.font = '12px monospace';
    const c = matrixSolved ? 'CRACKED!' : chars;
    for (let i = 0; i < drops.length; i++) {
        ctx.fillText(c[Math.floor(Math.random()*c.length)], i*14, drops[i]*14);
        if (drops[i]*14 > canvas.height && Math.random() > 0.975) drops[i] = 0;
        drops[i]++;
    }
}
setInterval(drawMatrix, 60);

function esc(s) {
    if (!s) return '';
    const d = document.createElement('div');
    d.appendChild(document.createTextNode(s));
    return d.innerHTML;
}
function fmtSpeed(s) {
    if (s >= 1e9) return (s/1e9).toFixed(2) + ' G/s';
    if (s >= 1e6) return (s/1e6).toFixed(1) + ' M/s';
    if (s >= 1e3) return (s/1e3).toFixed(0) + ' K/s';
    return s.toFixed(0) + ' /s';
}
function fmtSci(n) {
    if (!n || n === 0) return '0';
    const e = Math.floor(Math.log10(n));
    return (n / Math.pow(10, e)).toFixed(2) + 'e' + e;
}
function fmtNum(n) { return n.toString().replace(/\B(?=(\d{3})+(?!\d))/g, ','); }
function fmtETA(s) {
    if (!s || s <= 0) return '--';
    const d=Math.floor(s/86400), h=Math.floor((s%86400)/3600), m=Math.floor((s%3600)/60);
    if (d > 0) return d+'d '+h+'h '+m+'m';
    if (h > 0) return h+'h '+m+'m';
    return m+'m';
}

async function update() {
    try {
        const r = await fetch('/api/status');
        const d = await r.json();
        const p = d.project;

        // Project info
        if (p) {
            document.getElementById('project-info').innerHTML =
                '<div class="project-codename">' + p.codename + '</div>' +
                '<div class="project-info">' +
                '<span class="label">Target:</span><span class="value">' + p.target + '</span>' +
                '<span class="label">Status:</span><span class="value" style="color:var(--green)">' + p.status.toUpperCase() + '</span>' +
                '<span class="label">DP Bits:</span><span class="value">' + p.dp_bits + '</span>' +
                '<span class="label">Walk Table:</span><span class="value">' + (p.has_walk_table ? 'Ready' : 'Pending...') + '</span>' +
                '</div>';
        }

        // Stats
        document.getElementById('s-speed').textContent = fmtSpeed(d.total_speed);
        document.getElementById('s-dprate').textContent = d.dp_rate != null ? d.dp_rate.toFixed(1) + '/s' : '--';
        document.getElementById('s-dp').textContent = d.unique_dp || (p ? fmtNum(p.total_dp) : '0');
        document.getElementById('s-eff').textContent = d.efficiency != null ? d.efficiency.toFixed(0) + '%' : '--';
        document.getElementById('s-eta-card').textContent = fmtETA(d.eta_seconds);
        document.getElementById('s-coll').textContent = p ? p.collisions : 0;
        document.getElementById('s-agents').textContent = d.active_workers;
        document.getElementById('s-fill').textContent = d.table_fill != null ? d.table_fill.toFixed(2) + '%' : '--';
        document.getElementById('s-eta').textContent = fmtETA(d.eta_seconds);

        // Progress (linear: iterations / expected median)
        const pct = d.progress || 0;
        document.getElementById('pbar').style.width = Math.min(pct, 100) + '%';
        document.getElementById('ppct').textContent = pct.toFixed(1) + '%';

        // Uptime
        if (p && p.started_at) {
            document.getElementById('s-uptime').textContent = fmtETA(Date.now()/1000 - p.started_at);
        }

        // Solution
        if (p && p.solution) {
            matrixSolved = true;
            const banner = document.getElementById('solution-banner');
            banner.style.display = 'block';
            document.getElementById('solution-key').textContent = 'k = ' + p.solution;
            document.getElementById('solved-project').textContent = 'TARGET: ' + (p.codename || 'Unknown');
            if (p.serial) {
                document.getElementById('serial-key').textContent = p.serial;
                document.getElementById('serial-box').style.display = 'inline-block';
            }

            // Solve time
            if (p.started_at && p.solved_at) {
                const dt = p.solved_at - p.started_at;
                document.getElementById('solved-time').textContent =
                    'Cracked in ' + fmtETA(dt) + ' | ' + fmtSci(p.total_dp||0) + ' distinguished points';
            }

            // Podium: top 3 from leaderboard
            const medals = ['\u{1F947}','\u{1F948}','\u{1F949}'];
            const podDiv = document.getElementById('podium');
            if (d.leaderboard && d.leaderboard.length > 0 && podDiv.innerHTML === '') {
                const top3 = d.leaderboard.slice(0, 3);
                top3.forEach((e, i) => {
                    const iters = e.total_iters >= 1e9 ? (e.total_iters/1e9).toFixed(1)+'B' :
                                  e.total_iters >= 1e6 ? (e.total_iters/1e6).toFixed(0)+'M' :
                                  e.total_iters.toLocaleString();
                    podDiv.innerHTML += '<div class="podium-entry">' +
                        '<div class="podium-rank">' + medals[i] + '</div>' +
                        '<div class="podium-name">' + e.name + '</div>' +
                        '<div class="podium-stats">' + iters + ' iters | ' + (e.total_dp||0) + ' DPs</div>' +
                        '</div>';
                });
            }

            // All participants
            const partDiv = document.getElementById('participants');
            if (d.leaderboard && d.leaderboard.length > 3 && partDiv.innerHTML === '') {
                const rest = d.leaderboard.slice(3).map(e => e.name);
                partDiv.innerHTML = 'Also contributed: <span>' + rest.join('</span>, <span>') + '</span>';
            } else if (d.leaderboard && d.leaderboard.length > 0 && partDiv.innerHTML === '') {
                partDiv.innerHTML = d.leaderboard.length + ' warrior' + (d.leaderboard.length>1?'s':'') + ' made this possible';
            }
        }

        // Workers
        const tb = document.getElementById('workers-tb');
        tb.innerHTML = '';
        d.workers.sort((a,b) => b.speed - a.speed);
        if (d.workers.length === 0) {
            tb.innerHTML = '<tr><td colspan="6" style="text-align:center;color:var(--dim)">Waiting for agents...</td></tr>';
        } else {
            d.workers.forEach(w => {
                const cls = w.status==='active'?'active':(w.status==='idle'?'idle':'offline');
                const tr = document.createElement('tr');
                tr.innerHTML = '<td><span class="dot '+cls+'"></span>'+esc(w.name)+'</td>'+
                    '<td>'+esc(w.gpu)+'</td>'+
                    '<td style="color:var(--green)">'+fmtSpeed(w.speed)+'</td>'+
                    '<td>'+fmtNum(w.dp_sent)+'</td>'+
                    '<td style="color:var(--dim)">'+esc(w.version||'-')+'</td>'+
                    '<td style="color:var(--dim)">'+esc(w.notes||'-')+'</td>';
                tb.appendChild(tr);
            });
        }

        // Leaderboard
        const ltb = document.getElementById('lb-tb');
        ltb.innerHTML = '';
        if (d.leaderboard.length === 0) {
            ltb.innerHTML = '<tr><td colspan="4" style="text-align:center;color:var(--dim)">No data yet</td></tr>';
        } else {
            d.leaderboard.forEach(e => {
                const cls = e.rank===1?'gold':(e.rank===2?'silver':(e.rank===3?'bronze':''));
                const tr = document.createElement('tr');
                tr.innerHTML = '<td class="lb-rank '+cls+'">#'+e.rank+'</td>'+
                    '<td>'+esc(e.name)+'</td>'+
                    '<td style="color:var(--green)">'+fmtSci(e.total_iters)+'</td>'+
                    '<td>'+fmtNum(e.total_dp)+'</td>';
                ltb.appendChild(tr);
            });
        }

        // Queue
        const ql = document.getElementById('queue-list');
        ql.innerHTML = '';
        if (d.projects_queue.length === 0) {
            ql.innerHTML = '<span style="color:var(--dim)">No projects</span>';
        } else {
            d.projects_queue.forEach(proj => {
                const div = document.createElement('div');
                div.className = 'queue-item ' + proj.status;
                div.innerHTML = '<strong>' + proj.codename + '</strong> &mdash; ' + proj.target +
                    ' <span class="queue-status ' + proj.status + '">[' + proj.status.toUpperCase() + ']</span>' +
                    (proj.solution ? ' <span style="color:var(--green)">k=' + proj.solution + '</span>' : '');
                ql.appendChild(div);
            });
        }

        // Activity
        const al = document.getElementById('act-log');
        al.innerHTML = '';
        d.activity.forEach(e => {
            const div = document.createElement('div');
            div.className = 'entry';
            div.textContent = '> ' + e;
            al.appendChild(div);
        });
    } catch(e) { console.error('Update error:', e); }
}
setInterval(update, 1000);
update();

// Download bar
(async () => {
    try {
        const r = await fetch('/api/download-info');
        const d = await r.json();
        if (d.available) {
            const bar = document.getElementById('download-bar');
            bar.style.display = 'flex';
            const sizeMB = (d.size / 1048576).toFixed(1);
            document.getElementById('dl-size').textContent = '(' + sizeMB + ' MB)';
            document.getElementById('dl-sha').textContent = d.sha1;
        }
    } catch(e) {}
})();

// News
async function loadNews() {
    try {
        const r = await fetch('/api/news');
        const news = await r.json();
        const panel = document.getElementById('news-panel');
        const list = document.getElementById('news-list');
        if (!news || news.length === 0) { panel.style.display = 'none'; return; }
        panel.style.display = 'block';
        list.innerHTML = '';
        news.forEach(n => {
            const div = document.createElement('div');
            div.className = 'news-item' + (n.pinned ? ' pinned' : '');
            div.innerHTML = '<span class="news-title">' + n.title + '</span><span class="news-date">' + n.timestamp + '</span>' +
                (n.content ? '<div class="news-body">' + n.content + '</div>' : '');
            list.appendChild(div);
        });
    } catch(e) {}
}
loadNews();
setInterval(loadNews, 30000);

// Chat
let lastChatId = '';
let chatName = localStorage.getItem('chatName') || '';
if (chatName) document.getElementById('chat-name').value = chatName;

async function loadChat() {
    try {
        const url = lastChatId ? '/api/chat?after=' + lastChatId : '/api/chat';
        const r = await fetch(url);
        const msgs = await r.json();
        if (!msgs || msgs.length === 0) {
            if (!lastChatId) document.getElementById('chat-box').innerHTML = '<span style="color:var(--dim)">No messages yet. Say hello!</span>';
            return;
        }
        if (!lastChatId) document.getElementById('chat-box').innerHTML = '';
        const box = document.getElementById('chat-box');
        msgs.forEach(m => {
            const div = document.createElement('div');
            div.className = 'chat-msg';
            div.id = 'msg-' + m.id;
            const likes = m.likes || 0;
            const likeIcon = likes > 0 ? '&#9829; ' + likes : '&#9825;';
            div.innerHTML = '<span class="chat-name">' + esc(m.name) + '</span>' +
                '<span class="chat-time">' + m.timestamp + '</span>' +
                '<span class="chat-likes" onclick="likeMsg(\'' + m.id + '\')" title="Like">' + likeIcon + '</span>' +
                '<span class="chat-delete" onclick="deleteMsg(\'' + m.id + '\')" title="Delete">&#128465;</span>' +
                '<br><span class="chat-text">' + esc(m.message) + '</span>';
            box.appendChild(div);
            lastChatId = m.id;
        });
        box.scrollTop = box.scrollHeight;
    } catch(e) {}
}

function esc(s) {
    const d = document.createElement('div');
    d.textContent = s;
    return d.innerHTML;
}

async function sendChat() {
    const nameEl = document.getElementById('chat-name');
    const msgEl = document.getElementById('chat-msg');
    const name = nameEl.value.trim();
    const msg = msgEl.value.trim();
    if (!name || !msg) return;
    localStorage.setItem('chatName', name);
    try {
        const r = await fetch('/api/chat', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({name: name, message: msg})
        });
        if (r.ok) {
            msgEl.value = '';
            loadChat();
        } else {
            const err = await r.json();
            if (err.error) alert(err.error);
        }
    } catch(e) { alert('Send failed'); }
}

async function likeMsg(mid) {
    try {
        const r = await fetch('/api/chat/' + mid + '/like', {method:'POST'});
        const data = await r.json();
        if (data.likes !== undefined) {
            const el = document.querySelector('#msg-' + mid + ' .chat-likes');
            if (el) el.innerHTML = '&#9829; ' + data.likes;
        }
    } catch(e) {}
}

async function deleteMsg(mid) {
    if (!confirm('Delete this message?')) return;
    try {
        const r = await fetch('/api/chat/' + mid, {method:'DELETE'});
        if (r.ok) {
            const el = document.getElementById('msg-' + mid);
            if (el) el.remove();
        }
    } catch(e) {}
}

document.getElementById('chat-msg').addEventListener('keydown', function(e) {
    if (e.key === 'Enter') sendChat();
});

loadChat();
setInterval(loadChat, 5000);
</script>
</body>
</html>"""

# ================================================================
# Admin HTML
# ================================================================
# ================================================================
# Login Page HTML (Cyberpunk Theme)
# ================================================================
LOGIN_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>ARMADILLO // LOGIN</title>
<link href="https://fonts.googleapis.com/css2?family=Share+Tech+Mono&display=swap" rel="stylesheet">
<style>
* { margin:0; padding:0; box-sizing:border-box; }
body { background:#0a0a0f; color:#c9d1d9; font-family:'Share Tech Mono',monospace;
       display:flex; justify-content:center; align-items:center; min-height:100vh; }
.login-box { background:#0d1117; border:1px solid #1a3a2a; border-radius:6px; padding:40px;
             width:380px; position:relative; overflow:hidden; }
.login-box::before { content:''; position:absolute; top:0; left:0; right:0; height:2px;
                     background:linear-gradient(90deg, transparent, #00ff41, transparent);
                     animation:scanline 3s linear infinite; }
@keyframes scanline { 0%{opacity:0.3} 50%{opacity:1} 100%{opacity:0.3} }
h1 { color:#00ff41; letter-spacing:4px; font-size:1.1em; text-align:center; margin-bottom:8px; }
.subtitle { color:#6e7681; font-size:0.75em; text-align:center; margin-bottom:30px; letter-spacing:2px; }
label { display:block; color:#6e7681; font-size:0.8em; text-transform:uppercase; letter-spacing:1px; margin-bottom:6px; }
input[type="password"] { width:100%; padding:12px 14px; background:#161b22; border:1px solid #1a3a2a;
                         color:#00ff41; font-family:inherit; font-size:1em; border-radius:3px;
                         letter-spacing:3px; }
input:focus { border-color:#00ff41; outline:none; box-shadow:0 0 10px rgba(0,255,65,0.15); }
button { width:100%; background:#00ff41; color:#0a0a0f; border:none; padding:12px; cursor:pointer;
         font-family:inherit; font-weight:bold; font-size:0.9em; letter-spacing:3px; margin-top:20px;
         border-radius:3px; transition:background 0.2s; }
button:hover { background:#00cc33; }
.error { background:rgba(255,51,51,0.1); color:#ff3333; border:1px solid #ff3333; padding:10px;
         border-radius:3px; margin-top:15px; text-align:center; font-size:0.85em; }
.back { display:block; text-align:center; margin-top:20px; color:#6e7681; font-size:0.8em; text-decoration:none; }
.back:hover { color:#00d4ff; }
</style>
</head>
<body>
<form class="login-box" method="POST" action="/admin/login">
    <h1>ADMIN ACCESS</h1>
    <div class="subtitle">ARMADILLO ECDLP DISTRIBUTED SOLVER</div>
    <label>PASSWORD</label>
    <input type="password" name="password" autofocus autocomplete="current-password" placeholder="&#9679;&#9679;&#9679;&#9679;&#9679;&#9679;&#9679;&#9679;">
    <button type="submit">AUTHENTICATE</button>
    <!--ERROR-->
    <a class="back" href="/">&#8592; BACK TO DASHBOARD</a>
</form>
</body>
</html>"""

ADMIN_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>ARMADILLO // ADMIN</title>
<link href="https://fonts.googleapis.com/css2?family=Share+Tech+Mono&display=swap" rel="stylesheet">
<style>
* { margin:0; padding:0; box-sizing:border-box; }
body { background:#0a0a0f; color:#c9d1d9; font-family:'Share Tech Mono',monospace; padding:30px; }
h1 { color:#00ff41; letter-spacing:4px; margin-bottom:20px; }
h2 { color:#00d4ff; font-size:0.85em; letter-spacing:2px; margin:20px 0 10px; text-transform:uppercase; }
.panel { background:#0d1117; border:1px solid #1a3a2a; border-radius:4px; padding:20px; margin-bottom:20px; }
label { display:block; color:#6e7681; font-size:0.8em; margin-top:10px; text-transform:uppercase; letter-spacing:1px; }
input, select, textarea { width:100%; padding:8px 10px; margin-top:4px; background:#161b22; border:1px solid #1a3a2a; color:#c9d1d9; font-family:inherit; border-radius:3px; }
input:focus, select:focus { border-color:#00ff41; outline:none; }
button { background:#00ff41; color:#0a0a0f; border:none; padding:10px 25px; cursor:pointer; font-family:inherit; font-weight:bold; letter-spacing:2px; margin-top:15px; border-radius:3px; }
button:hover { background:#00cc33; }
.cert-btn { background:#1a3a2a; color:#00d4ff; padding:5px 10px; margin:3px; cursor:pointer; border:1px solid #1a3a2a; font-family:inherit; font-size:0.8em; border-radius:3px; }
.cert-btn:hover { border-color:#00d4ff; }
.msg { padding:10px; margin-top:10px; border-radius:3px; display:none; }
.msg.ok { background:rgba(0,255,65,0.1); color:#00ff41; border:1px solid #00ff41; }
.msg.err { background:rgba(255,51,51,0.1); color:#ff3333; border:1px solid #ff3333; }
a { color:#ff00ff; }
table { width:100%; border-collapse:collapse; margin-top:10px; }
th { color:#6e7681; text-align:left; font-size:0.75em; text-transform:uppercase; letter-spacing:1px; padding:6px 8px; border-bottom:1px solid #1a3a2a; }
td { padding:6px 8px; border-bottom:1px solid #0d1117; font-size:0.85em; }
.btn-rm { background:#ff3333; color:#fff; border:none; padding:4px 12px; cursor:pointer; font-family:inherit; font-size:0.75em; letter-spacing:1px; border-radius:3px; text-transform:uppercase; }
.btn-rm:hover { background:#cc0000; }
.dot-s { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:6px; }
.dot-s.active { background:#00ff41; }
.dot-s.idle { background:#ffb000; }
.dot-s.offline { background:#ff3333; opacity:0.6; }
.btn-edit { background:#00d4ff; color:#0a0a0f; border:none; padding:4px 12px; cursor:pointer; font-family:inherit; font-size:0.75em; letter-spacing:1px; border-radius:3px; text-transform:uppercase; margin-right:4px; }
.btn-edit:hover { background:#00aacc; }
.modal-overlay { display:none; position:fixed; top:0; left:0; width:100%; height:100%; background:rgba(0,0,0,0.8); z-index:1000; justify-content:center; align-items:center; }
.modal-overlay.show { display:flex; }
.modal { background:#0d1117; border:1px solid #00d4ff; border-radius:6px; padding:25px; width:90%; max-width:500px; }
.modal h2 { color:#00d4ff; font-size:0.9em; letter-spacing:2px; margin-bottom:15px; }
.modal-btns { display:flex; gap:10px; margin-top:15px; }
.modal-btns button { flex:1; }
.btn-cancel { background:#333; color:#c9d1d9; border:none; padding:10px; cursor:pointer; font-family:inherit; letter-spacing:1px; border-radius:3px; }
.btn-cancel:hover { background:#444; }
</style>
</head>
<body>
<h1>ARMADILLO // ADMIN PANEL</h1>
<p><a href="/">Back to Dashboard</a> | <a href="/admin/logout" style="color:#ff3333">Logout</a></p>

<div class="panel">
<h2>// Create New Project</h2>
<p style="color:#6e7681;font-size:0.8em;margin-bottom:10px">Quick fill from ECDSA-113 certificates:</p>
<div id="cert-btns"></div>
<button class="cert-btn" onclick="fillV964()" style="background:#2a1a3a;color:#ff00ff;border-color:#ff00ff">V9.64 TEST</button>

<label>Codename</label>
<input id="f-codename" placeholder="e.g. THUNDERSTRIKE">
<label>Target Name</label>
<input id="f-target" placeholder="e.g. reg3.exe">
<label>Description (optional)</label>
<textarea id="f-desc" rows="2" placeholder="Optional notes about this target"></textarea>
<label>Base Point G.x (hex)</label>
<input id="f-gx" placeholder="hex value">
<label>Base Point G.y (hex)</label>
<input id="f-gy" placeholder="hex value">
<label>Public Point Q.x (hex)</label>
<input id="f-qx" placeholder="hex value">
<label>Public Point Q.y (hex)</label>
<input id="f-qy" placeholder="hex value">
<label>BasePoint Init Seed (hex, for keygen)</label>
<input id="f-basep" placeholder="e.g. 13A01749 (optional)">
<label>DP Bits</label>
<input id="f-dp" type="number" value="25">
<button onclick="createProject()">CREATE PROJECT</button>
<div class="msg" id="msg"></div>
</div>

<div class="panel">
<h2>// Workers Management</h2>
<div id="workers-list">Loading...</div>
</div>

<div class="panel">
<h2>// Current Projects</h2>
<div id="projects-list">Loading...</div>
</div>

<div class="panel">
<h2>// News Management</h2>
<label>Title</label>
<input id="n-title" placeholder="News title...">
<label>Content (optional)</label>
<textarea id="n-content" rows="3" placeholder="News body..."></textarea>
<label style="display:inline-flex;align-items:center;gap:6px;cursor:pointer"><input type="checkbox" id="n-pinned"> Pinned</label>
<button onclick="createNews()" style="margin-top:8px">POST NEWS</button>
<div class="msg" id="n-msg" style="display:none"></div>
<div id="news-admin-list" style="margin-top:12px"></div>
</div>

<div class="modal-overlay" id="edit-modal">
<div class="modal">
    <h2>// Edit Project</h2>
    <input type="hidden" id="e-id">
    <label>Codename</label>
    <input id="e-codename">
    <label>Target</label>
    <input id="e-target">
    <label>Description</label>
    <textarea id="e-desc" rows="2"></textarea>
    <label>DP Bits</label>
    <input id="e-dp" type="number">
    <div class="modal-btns">
        <button onclick="saveProject()">SAVE</button>
        <button class="btn-cancel" onclick="closeEditModal()">CANCEL</button>
    </div>
    <div class="msg" id="e-msg"></div>
</div>
</div>

<script>
const CERTS = """ + json.dumps(ENC_CERTS) + r""";
const V964 = """ + json.dumps(V964) + r""";
// Generate cert buttons
const btns = document.getElementById('cert-btns');
CERTS.forEach((c, i) => {
    const b = document.createElement('button');
    b.className = 'cert-btn';
    b.textContent = 'Cert #' + i + ' (0x' + c.basep + ')';
    b.onclick = () => fillCert(i);
    btns.appendChild(b);
});

function fillCert(i) {
    const c = CERTS[i];
    document.getElementById('f-codename').value = 'CERT_' + i;
    document.getElementById('f-target').value = 'ECDSA-113 Cert #' + i + ' (BaseP: 0x' + c.basep + ')';
    document.getElementById('f-gx').value = c.gx;
    document.getElementById('f-gy').value = c.gy;
    document.getElementById('f-qx').value = c.qx;
    document.getElementById('f-qy').value = c.qy;
    document.getElementById('f-basep').value = c.basep;
}
function fillV964() {
    document.getElementById('f-codename').value = 'TEST_V964';
    document.getElementById('f-target').value = 'Armadillo v9.64 (known secret)';
    document.getElementById('f-gx').value = V964.gx;
    document.getElementById('f-gy').value = V964.gy;
    document.getElementById('f-qx').value = V964.qx;
    document.getElementById('f-qy').value = V964.qy;
    document.getElementById('f-basep').value = '';
}

async function createProject() {
    const msg = document.getElementById('msg');
    try {
        const body = {
            codename: document.getElementById('f-codename').value,
            target: document.getElementById('f-target').value,
            description: document.getElementById('f-desc').value,
            gx: document.getElementById('f-gx').value,
            gy: document.getElementById('f-gy').value,
            qx: document.getElementById('f-qx').value,
            qy: document.getElementById('f-qy').value,
            dp_bits: parseInt(document.getElementById('f-dp').value) || 25,
            basep: document.getElementById('f-basep').value,
        };
        const r = await fetch('/api/projects', {
            method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)
        });
        const d = await r.json();
        if (r.ok) {
            msg.className = 'msg ok'; msg.style.display = 'block';
            msg.textContent = 'Project "' + d.codename + '" created (' + d.status + ')';
            loadProjects();
        } else {
            msg.className = 'msg err'; msg.style.display = 'block';
            msg.textContent = 'Error: ' + (d.error || JSON.stringify(d));
        }
    } catch(e) {
        msg.className = 'msg err'; msg.style.display = 'block';
        msg.textContent = 'Error: ' + e.message;
    }
}

async function loadWorkers() {
    try {
        const r = await fetch('/api/status');
        const d = await r.json();
        const div = document.getElementById('workers-list');
        if (d.workers.length === 0) { div.innerHTML = '<span style="color:#6e7681">No workers connected</span>'; return; }
        let html = '<table><tr><th>Status</th><th>Name</th><th>GPU</th><th>Speed</th><th>DPs</th><th>Ver</th><th>Notes</th><th></th></tr>';
        d.workers.forEach(w => {
            const cls = w.status==='active'?'active':(w.status==='idle'?'idle':'offline');
            const spd = w.speed > 1e9 ? (w.speed/1e9).toFixed(2)+' G/s' : w.speed > 1e6 ? (w.speed/1e6).toFixed(1)+' M/s' : w.speed.toFixed(0)+' /s';
            html += '<tr>' +
                '<td><span class="dot-s '+cls+'"></span>'+w.status.toUpperCase()+'</td>' +
                '<td style="color:#ffb000">'+esc(w.name)+'</td>' +
                '<td>'+esc(w.gpu)+'</td>' +
                '<td style="color:#00ff41">'+spd+'</td>' +
                '<td>'+w.dp_sent+'</td>' +
                '<td style="color:#6e7681">'+esc(w.version||'-')+'</td>' +
                '<td style="color:#6e7681">'+esc(w.notes||'-')+'</td>' +
                '<td><button class="btn-rm" onclick="removeWorker(\''+esc(w.id)+'\',\''+esc(w.name)+'\')">REMOVE</button></td>' +
                '</tr>';
        });
        html += '</table>';
        div.innerHTML = html;
    } catch(e) { document.getElementById('workers-list').textContent = 'Error loading workers'; }
}

async function removeWorker(wid, name) {
    if (!confirm('Remove worker "'+name+'"?')) return;
    try {
        const r = await fetch('/admin/api/worker/'+wid, {method:'DELETE'});
        const d = await r.json();
        if (r.ok) { loadWorkers(); }
        else { alert('Error: '+(d.error||'Unknown')); }
    } catch(e) { alert('Error: '+e.message); }
}

let projectsCache = [];
async function loadProjects() {
    try {
        const r = await fetch('/api/projects');
        projectsCache = await r.json();
        const div = document.getElementById('projects-list');
        if (projectsCache.length === 0) { div.innerHTML = '<span style="color:#6e7681">No projects</span>'; return; }
        let html = '<table><tr><th>Codename</th><th>Target</th><th>Status</th><th>DPs</th><th>Solution</th><th></th></tr>';
        projectsCache.forEach(p => {
            const sc = p.status === 'active' ? '#00ff41' : (p.status === 'solved' ? '#ffb000' : '#6e7681');
            html += '<tr><td style="color:#ffb000">' + p.codename + '</td><td>' + p.target + '</td>' +
                '<td style="color:' + sc + '">' + p.status.toUpperCase() + '</td>' +
                '<td>' + (p.total_dp || 0) + '</td>' +
                '<td style="color:#00ff41;font-size:0.8em">' + (p.solution || '-') + '</td>' +
                '<td><button class="btn-edit" onclick="openEditModal(\''+p.id+'\')">EDIT</button></td></tr>';
        });
        html += '</table>';
        div.innerHTML = html;
    } catch(e) { document.getElementById('projects-list').textContent = 'Error loading projects'; }
}

function openEditModal(pid) {
    const p = projectsCache.find(x => x.id === pid);
    if (!p) return;
    document.getElementById('e-id').value = p.id;
    document.getElementById('e-codename').value = p.codename;
    document.getElementById('e-target').value = p.target;
    document.getElementById('e-desc').value = p.description || '';
    document.getElementById('e-dp').value = p.dp_bits;
    document.getElementById('e-msg').style.display = 'none';
    document.getElementById('edit-modal').classList.add('show');
}

function closeEditModal() {
    document.getElementById('edit-modal').classList.remove('show');
}

async function saveProject() {
    const pid = document.getElementById('e-id').value;
    const msg = document.getElementById('e-msg');
    try {
        const body = {
            codename: document.getElementById('e-codename').value,
            target: document.getElementById('e-target').value,
            description: document.getElementById('e-desc').value,
            dp_bits: parseInt(document.getElementById('e-dp').value) || 25,
        };
        const r = await fetch('/admin/api/project/'+pid, {
            method:'PATCH', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)
        });
        const d = await r.json();
        if (r.ok) {
            msg.className='msg ok'; msg.style.display='block';
            msg.textContent='Project updated!';
            loadProjects();
            setTimeout(closeEditModal, 800);
        } else {
            msg.className='msg err'; msg.style.display='block';
            msg.textContent='Error: '+(d.error||'Unknown');
        }
    } catch(e) {
        msg.className='msg err'; msg.style.display='block';
        msg.textContent='Error: '+e.message;
    }
}
async function createNews() {
    const msg = document.getElementById('n-msg');
    const title = document.getElementById('n-title').value.trim();
    if (!title) { msg.className='msg err'; msg.style.display='block'; msg.textContent='Title required'; return; }
    try {
        const body = {
            title: title,
            content: document.getElementById('n-content').value.trim(),
            pinned: document.getElementById('n-pinned').checked
        };
        const r = await fetch('/admin/api/news', {
            method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)
        });
        if (r.ok) {
            msg.className='msg ok'; msg.style.display='block'; msg.textContent='News posted!';
            document.getElementById('n-title').value='';
            document.getElementById('n-content').value='';
            document.getElementById('n-pinned').checked=false;
            loadAdminNews();
        } else {
            const d = await r.json();
            msg.className='msg err'; msg.style.display='block'; msg.textContent='Error: '+(d.error||'Unknown');
        }
    } catch(e) { msg.className='msg err'; msg.style.display='block'; msg.textContent='Error: '+e.message; }
}

async function loadAdminNews() {
    try {
        const r = await fetch('/api/news');
        const news = await r.json();
        const div = document.getElementById('news-admin-list');
        if (!news || news.length === 0) { div.innerHTML = '<span style="color:#6e7681">No news posts</span>'; return; }
        let html = '<table><tr><th>Date</th><th>Title</th><th>Pinned</th><th></th></tr>';
        news.forEach(n => {
            html += '<tr><td style="color:#6e7681;font-size:0.85em">'+n.timestamp+'</td>' +
                '<td style="color:#ffb000">'+n.title+'</td>' +
                '<td>'+(n.pinned?'YES':'-')+'</td>' +
                '<td><button class="btn-rm" onclick="deleteNews(\''+n.id+'\',\''+n.title+'\')">DELETE</button></td></tr>';
        });
        html += '</table>';
        div.innerHTML = html;
    } catch(e) {}
}

async function deleteNews(nid, title) {
    if (!confirm('Delete news: "'+title+'"?')) return;
    try {
        const r = await fetch('/admin/api/news/'+nid, {method:'DELETE'});
        if (r.ok) loadAdminNews();
        else alert('Error deleting news');
    } catch(e) { alert('Error: '+e.message); }
}

loadWorkers();
loadProjects();
loadAdminNews();
setInterval(loadWorkers, 5000);
setInterval(loadProjects, 10000);
</script>
</body>
</html>"""

# ================================================================
# Main
# ================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Armadillo ECDLP Distributed Solver - Server")
    parser.add_argument("--port", type=int, default=8080, help="Server port (default: 8080)")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    parser.add_argument("--admin-password", default="", help="Admin panel password (auto-generated if not set)")
    parser.add_argument("--data-dir", default=".", help="Directory for state files")
    parser.add_argument("--dp-bits", type=int, default=25, help="DP bits for initial project (default: 25)")
    parser.add_argument("--codename", default="", help="Codename for initial project")
    parser.add_argument("--save-interval", type=int, default=43200, help="DP checkpoint interval in seconds (default: 43200 = 12h)")
    parser.add_argument("--cert-file", default="", help="Load cert from JSON file (REQUIRED for new projects. Generate with akt_to_solver.py)")
    args = parser.parse_args()

    state.data_dir = args.data_dir
    os.makedirs(args.data_dir, exist_ok=True)

    # Admin password setup
    admin_password = args.admin_password
    if not admin_password:
        admin_password = secrets.token_urlsafe(16)
        print(f"\n  [!] Auto-generated admin password: {admin_password}")
        print(f"  [!] Use --admin-password to set a custom one\n")
    state.set_password(admin_password)

    print("=" * 60)
    print(f"  ARMADILLO ECDLP -- DISTRIBUTED SOLVER SERVER v{SERVER_VERSION}")
    print("  Curve: y^2+xy = x^3+x^2+1 over GF(2^113)")
    print("=" * 60)

    load_state()

    # Create initial project from cert file ONLY.
    # Curve parameters must be generated by akt_to_solver.py preflight tool.
    # No hardcoded certs, no manual parameters — single source of truth.
    if args.cert_file:
        try:
            with open(args.cert_file, 'r') as f:
                cert = json.load(f)
            required = ["gx", "gy", "qx", "qy"]
            missing = [k for k in required if k not in cert]
            if missing:
                print(f"  ERROR: cert file missing fields: {missing}")
                print(f"  Required: name, basep, gx, gy, qx, qy (hex strings)")
                sys.exit(1)
            codename = args.codename or cert.get("name", "CUSTOM")
            dp = cert.get("dp_bits", args.dp_bits)
            basep = cert.get("basep", "")
            p = Project(codename, f"ECDSA-113 Custom (BaseP: 0x{basep})" if basep else "ECDSA-113 Custom",
                        cert["gx"], cert["gy"], cert["qx"], cert["qy"], dp,
                        basep=basep)
            p.status = "active"; p.started_at = time.time()
            restore_project_metadata(p)
            state.projects.append(p)
            load_project_dp(p)
            print(f"  Project: {codename} (from {args.cert_file})")
            print(f"  G = ({cert['gx']}, {cert['gy']})")
            print(f"  Q = ({cert['qx']}, {cert['qy']})")
            if basep: print(f"  BasepointInit = 0x{basep}")
        except FileNotFoundError:
            print(f"  ERROR: cert file not found: {args.cert_file}")
            sys.exit(1)
        except json.JSONDecodeError as e:
            print(f"  ERROR: invalid JSON in {args.cert_file}: {e}")
            sys.exit(1)

    print(f"\n  Dashboard:  http://localhost:{args.port}")
    print(f"  Admin:      http://localhost:{args.port}/admin")
    print(f"  API:        http://localhost:{args.port}/api/status")
    print(f"  Data dir:   {os.path.abspath(args.data_dir)}")
    print()

    # Start background thread
    bg = threading.Thread(target=background_loop, args=(args.save_interval,), daemon=True)
    bg.start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
