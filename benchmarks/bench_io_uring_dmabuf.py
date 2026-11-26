#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reproducible probe and A/B benchmark for Python vs C++ io_uring rings.

Supports both host fixed buffers and real /dev/udmabuf DMA-BUF buffers on
raw NVMe block devices or DMA-BUF-enabled filesystems (ext4 / XFS RFC).
All filesystem tests create and clean up isolated temporary directories and
never modify existing files.
"""

from __future__ import annotations

import argparse
import ctypes
import fcntl
import mmap
import os
import statistics
import struct
import tempfile
import threading
import time
from typing import List

from fastsafetensors.io_uring_dmabuf import new_ring

_UDMABUF_CREATE = (1 << 30) | (24 << 16) | (ord("u") << 8) | 0x42
_UDMABUF_FLAGS_CLOEXEC = 0x01
_MFD_ALLOW_SEALING = getattr(os, "MFD_ALLOW_SEALING", 0x0002)
_F_ADD_SEALS = getattr(fcntl, "F_ADD_SEALS", 1033)
_F_SEAL_SHRINK = getattr(fcntl, "F_SEAL_SHRINK", 0x0002)
_libc = ctypes.CDLL(None, use_errno=True)


def make_udmabuf(size: int):
    memfd = os.memfd_create("fst-bench-udmabuf", _MFD_ALLOW_SEALING)
    os.ftruncate(memfd, size)
    fcntl.fcntl(memfd, _F_ADD_SEALS, _F_SEAL_SHRINK)
    dev = os.open("/dev/udmabuf", os.O_RDWR | os.O_CLOEXEC)
    try:
        arg = ctypes.create_string_buffer(
            struct.pack("IIQQ", memfd, _UDMABUF_FLAGS_CLOEXEC, 0, size)
        )
        fd = _libc.ioctl(dev, ctypes.c_ulong(_UDMABUF_CREATE), arg)
        if fd < 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))
    finally:
        os.close(dev)
    view = mmap.mmap(memfd, size)
    os.close(memfd)
    return fd, view


def _fallocate(fd: int, mode: int, offset: int, length: int) -> None:
    rc = _libc.fallocate(
        ctypes.c_int(fd),
        ctypes.c_int(mode),
        ctypes.c_int64(offset),
        ctypes.c_int64(length),
    )
    if rc != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))


def run_fs_probe(base_dir: str) -> None:
    """Verify READ_FIXED, WRITE_FIXED, EOF short read, holes, and extents."""
    print(f"\n=== Filesystem DMA-BUF probe (temp dir under {base_dir}) ===")
    with tempfile.TemporaryDirectory(prefix="fst_dmabuf_probe_", dir=base_dir) as d:
        ring = new_ring(entries=32, buffer_slots=8, backend="cpp")
        try:
            # 1 & 2) Basic 1 MiB READ_FIXED + 16x64 KiB wrap-around
            size = 1 << 20
            p1 = os.path.join(d, "basic_read.bin")
            payload = os.urandom(size)
            with open(p1, "wb") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            dmabuf, view = make_udmabuf(size)
            tfd = os.open(p1, os.O_RDONLY | os.O_DIRECT)
            try:
                try:
                    slot = ring.register_dmabuf(dmabuf, tfd)
                except OSError as exc:
                    print(f"  [1] register_dmabuf: {exc}")
                    return
                try:
                    ud = ring.read_fixed(tfd, 0, slot, 0, size)
                    ring.submit(1)
                    res = ring.wait(ud)
                    print(
                        f"  [1] Basic 1 MiB READ_FIXED: res={res}, match={res == size and view[:] == payload}"
                    )

                    view[:] = b"\x00" * size
                    chunk = 64 * 1024
                    ops = [(off, slot, off, chunk) for off in range(0, size, chunk)]
                    results = ring.read_fixed_runs(tfd, ops, queue_depth=4)
                    ok2 = results == [chunk] * len(ops) and view[:] == payload
                    print(f"  [2] Multi-SQE 16x64 KiB (QD=4) READ_FIXED: ok={ok2}")
                finally:
                    ring.unregister(slot)
            finally:
                os.close(tfd)
                view.close()
                os.close(dmabuf)

            # 3) Non-4 KiB tail short read
            tail_size = (256 * 1024) + 123
            aligned_size = (tail_size + 4095) // 4096 * 4096
            p3 = os.path.join(d, "tail_read.bin")
            tail_payload = os.urandom(tail_size)
            with open(p3, "wb") as f:
                f.write(tail_payload)
                f.flush()
                os.fsync(f.fileno())
            dmabuf, view = make_udmabuf(aligned_size)
            tfd = os.open(p3, os.O_RDONLY | os.O_DIRECT)
            try:
                slot = ring.register_dmabuf(dmabuf, tfd)
                try:
                    ud = ring.read_fixed(tfd, 0, slot, 0, aligned_size)
                    ring.submit(1)
                    res = ring.wait(ud)
                    ok3 = res == tail_size and view[:tail_size] == tail_payload
                    print(
                        f"  [3] Non-4K tail ({tail_size} B) READ_FIXED: res={res}, match={ok3}"
                    )
                finally:
                    ring.unregister(slot)
            finally:
                os.close(tfd)
                view.close()
                os.close(dmabuf)

            # 4a) WRITE_FIXED overwrite
            wsize = 1 << 20
            p4a = os.path.join(d, "write_overwrite.bin")
            with open(p4a, "wb") as f:
                f.write(b"\x55" * wsize)
                f.flush()
                os.fsync(f.fileno())
            wpayload = os.urandom(wsize)
            dmabuf, view = make_udmabuf(wsize)
            view[:] = wpayload
            wfd = os.open(p4a, os.O_RDWR | os.O_DIRECT)
            try:
                slot = ring.register_dmabuf(dmabuf, wfd)
                try:
                    ud = ring.write_fixed(wfd, 0, slot, 0, wsize)
                    ring.submit(1)
                    res = ring.wait(ud)
                    os.fsync(wfd)
                    with open(p4a, "rb") as rf:
                        ok4a = res == wsize and rf.read() == wpayload
                    print(
                        f"  [4a] WRITE_FIXED overwrite 1 MiB: res={res}, match={ok4a}"
                    )
                finally:
                    ring.unregister(slot)
            finally:
                os.close(wfd)
                view.close()
                os.close(dmabuf)

            # 4b) WRITE_FIXED into fallocate unwritten extents
            p4b = os.path.join(d, "write_falloc.bin")
            wfd = os.open(p4b, os.O_CREAT | os.O_RDWR | os.O_TRUNC | os.O_DIRECT, 0o644)
            _fallocate(wfd, 0, 0, wsize)
            wpayload2 = os.urandom(wsize)
            dmabuf, view = make_udmabuf(wsize)
            view[:] = wpayload2
            try:
                slot = ring.register_dmabuf(dmabuf, wfd)
                try:
                    ud = ring.write_fixed(wfd, 0, slot, 0, wsize)
                    ring.submit(1)
                    res = ring.wait(ud)
                    os.fsync(wfd)
                    with open(p4b, "rb") as rf:
                        ok4b = res == wsize and rf.read() == wpayload2
                    print(
                        f"  [4b] WRITE_FIXED fallocate 1 MiB: res={res}, match={ok4b}"
                    )
                finally:
                    ring.unregister(slot)
            finally:
                os.close(wfd)
                view.close()
                os.close(dmabuf)

            # 5) Sparse hole READ_FIXED (registration succeeds; CQE returns -EOPNOTSUPP)
            ssize = 128 * 1024
            p5 = os.path.join(d, "sparse_hole.bin")
            with open(p5, "wb") as f:
                f.write(os.urandom(32 * 1024))
                f.seek(96 * 1024)
                f.write(os.urandom(32 * 1024))
                f.flush()
                os.fsync(f.fileno())
            dmabuf, view = make_udmabuf(ssize)
            view[:] = b"\xaa" * ssize
            tfd = os.open(p5, os.O_RDONLY | os.O_DIRECT)
            try:
                slot = ring.register_dmabuf(dmabuf, tfd)
                try:
                    ud = ring.read_fixed(tfd, 0, slot, 0, ssize)
                    ring.submit(1)
                    res = ring.wait(ud)
                    if res < 0:
                        print(
                            f"  [5] Sparse hole READ_FIXED: register=ok, "
                            f"CQE res={res} ({os.strerror(-res)})"
                        )
                    else:
                        print(f"  [5] Sparse hole READ_FIXED: register=ok, res={res}")
                finally:
                    ring.unregister(slot)
            finally:
                os.close(tfd)
                view.close()
                os.close(dmabuf)

            # 6) Fragmented multi-extent file
            fsize = 512 * 1024
            p6 = os.path.join(d, "frag_target.bin")
            p6_other = os.path.join(d, "frag_interleave.bin")
            fpayload = bytearray()
            with open(p6, "wb") as f1, open(p6_other, "wb") as f2:
                for _ in range(fsize // 4096):
                    blk = os.urandom(4096)
                    fpayload.extend(blk)
                    f1.write(blk)
                    f1.flush()
                    os.fsync(f1.fileno())
                    f2.write(b"\x11" * 4096)
                    f2.flush()
                    os.fsync(f2.fileno())
            dmabuf, view = make_udmabuf(fsize)
            tfd = os.open(p6, os.O_RDONLY | os.O_DIRECT)
            try:
                slot = ring.register_dmabuf(dmabuf, tfd)
                try:
                    ud = ring.read_fixed(tfd, 0, slot, 0, fsize)
                    ring.submit(1)
                    res = ring.wait(ud)
                    ok6 = res == fsize and view[:] == bytes(fpayload)
                    print(
                        f"  [6] Fragmented 512 KiB READ_FIXED: res={res}, match={ok6}"
                    )
                finally:
                    ring.unregister(slot)
            finally:
                os.close(tfd)
                view.close()
                os.close(dmabuf)
        finally:
            ring.close()


def run_read_pass(
    backend: str,
    fd: int,
    file_size: int,
    buf_size: int,
    block_size: int,
    queue_depth: int,
    use_udmabuf: bool,
    defer_taskrun: bool,
    fixed_file: bool,
    gil_contender: bool,
):
    entries = 1
    while entries < queue_depth * 2:
        entries <<= 1

    ring = new_ring(
        entries=entries,
        buffer_slots=4,
        backend=backend,
        coop_taskrun=True,
        defer_taskrun=defer_taskrun,
    )
    dmabuf_fd = -1
    if use_udmabuf:
        dmabuf_fd, buf = make_udmabuf(buf_size)
        base_addr = 0
        slot = ring.register_dmabuf(dmabuf_fd, fd)
    else:
        buf = mmap.mmap(-1, buf_size)
        buf[:] = b"\x00" * buf_size
        base_addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
        slot = ring.register_host(base_addr, buf_size)

    target_fd = fd
    if fixed_file and hasattr(ring, "register_files"):
        ring.register_files([fd])
        target_fd = 0

    ops = []
    off = 0
    while off + block_size <= file_size:
        buf_off = off % buf_size
        if buf_off + block_size > buf_size:
            buf_off = 0
        ops.append((off, slot, base_addr + buf_off, block_size))
        off += block_size

    stop_event = threading.Event()
    gil_iters = [0]

    def contender():
        acc = 0
        while not stop_event.is_set():
            for i in range(200):
                acc += i * i
            gil_iters[0] += 1
        return acc

    worker = None
    if gil_contender:
        worker = threading.Thread(target=contender, daemon=True)
        worker.start()

    try:
        t0 = time.perf_counter()
        c0 = time.process_time()
        if hasattr(ring, "read_fixed_runs"):
            results = ring.read_fixed_runs(
                target_fd, ops, queue_depth, fixed_file=fixed_file
            )
        else:
            tokens = []
            for foff, s, baddr, length in ops:
                while ring.inflight + ring.pending >= queue_depth:
                    ring.submit(wait_nr=1)
                tokens.append(ring.read_fixed(fd, foff, s, baddr, length))
            ring.submit()
            results = [ring.wait(t) for t in tokens]
        c1 = time.process_time()
        t1 = time.perf_counter()
    finally:
        if worker is not None:
            stop_event.set()
            worker.join()
        if fixed_file and hasattr(ring, "unregister_files"):
            ring.unregister_files()
        ring.unregister(slot)
        ring.close()
        buf.close()
        if dmabuf_fd >= 0:
            os.close(dmabuf_fd)

    bad = [r for r in results if r != block_size]
    if bad:
        raise RuntimeError(f"READ_FIXED errors (first 4): {bad[:4]}")
    return t1 - t0, c1 - c0, len(ops), len(ops) * block_size, gil_iters[0]


def run_write_bench(
    tmp_dir: str,
    file_size: int,
    buf_size: int,
    block_kibs: List[int],
    qd: int,
    repeat: int,
    use_udmabuf: bool,
) -> None:
    print(
        f"\n=== WRITE_FIXED (cpp-coop, udmabuf={use_udmabuf}, O_DIRECT + fsync, "
        f"{file_size >> 20} MiB, qd={qd}) ==="
    )
    print(f"{'blk_KiB':>8} {'wall_ms':>9} {'GiB/s':>8} {'kIOPS':>8} {'cpu_ms':>8}")
    print("-" * 46)
    dmabuf_fd = -1
    if use_udmabuf:
        dmabuf_fd, buf = make_udmabuf(buf_size)
        base_addr = 0
    else:
        buf = mmap.mmap(-1, buf_size)
        base_addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
    buf[:] = os.urandom(4096) * (buf_size // 4096)
    wpath = os.path.join(tmp_dir, "write_bench.bin")
    with open(wpath, "wb") as f:
        chunk = b"\x00" * (4 << 20)
        rem = file_size
        while rem > 0:
            n = min(len(chunk), rem)
            f.write(chunk[:n])
            rem -= n
        f.flush()
        os.fsync(f.fileno())

    wfd = os.open(wpath, os.O_RDWR | os.O_DIRECT)
    entries = 1
    while entries < qd * 2:
        entries <<= 1
    ring = new_ring(entries=entries, buffer_slots=4, backend="cpp", coop_taskrun=True)
    slot = (
        ring.register_dmabuf(dmabuf_fd, wfd)
        if use_udmabuf
        else ring.register_host(base_addr, buf_size)
    )
    try:
        for blk_kib in block_kibs:
            blk = blk_kib << 10
            if blk > buf_size:
                continue
            walls, cpus = [], []
            nops = file_size // blk
            for _ in range(repeat):
                t0 = time.perf_counter()
                c0 = time.process_time()
                tokens = []
                for idx in range(nops):
                    off = idx * blk
                    boff = off % buf_size
                    if boff + blk > buf_size:
                        boff = 0
                    while ring.inflight + ring.pending >= qd:
                        ring.submit(1)
                    tokens.append(
                        ring.write_fixed(wfd, off, slot, base_addr + boff, blk)
                    )
                if ring.pending > 0:
                    ring.submit(0)
                results = ring.wait_batch(tokens)
                os.fsync(wfd)
                c1 = time.process_time()
                t1 = time.perf_counter()
                bad = [r for r in results if r != blk]
                if bad:
                    raise RuntimeError(f"WRITE_FIXED errors (first 4): {bad[:4]}")
                walls.append(t1 - t0)
                cpus.append(c1 - c0)
            med_w = statistics.median(walls)
            med_c = statistics.median(cpus)
            gibps = (nops * blk / (1 << 30)) / med_w
            kiops = (nops / 1000.0) / med_w
            print(
                f"{blk_kib:>8} {med_w*1000:>9.2f} {gibps:>8.2f} {kiops:>8.1f} {med_c*1000:>8.2f}"
            )
    finally:
        ring.unregister(slot)
        ring.close()
        os.close(wfd)
        buf.close()
        if dmabuf_fd >= 0:
            os.close(dmabuf_fd)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--probe", action="store_true", help="Run filesystem DMA-BUF probe")
    p.add_argument("--bench", action="store_true", help="Run READ_FIXED A/B benchmark")
    p.add_argument(
        "--write-bench", action="store_true", help="Run WRITE_FIXED benchmark"
    )
    p.add_argument("--target", default="", help="Existing file or raw block device")
    p.add_argument("--dir", default=".", help="Directory for isolated temp files")
    p.add_argument("--size-mib", type=int, default=256)
    p.add_argument("--buf-mib", type=int, default=64)
    p.add_argument(
        "--block-kib", type=int, nargs="+", default=[4, 64, 256, 1024, 16384]
    )
    p.add_argument("--qd", type=int, default=64)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--direct", action="store_true")
    p.add_argument("--udmabuf", action="store_true")
    p.add_argument("--gil", action="store_true", help="Include GIL contention sweep")
    args = p.parse_args()

    if not (args.probe or args.bench or args.write_bench):
        args.bench = True

    print(f"Kernel: {os.uname().release}")
    if args.probe:
        run_fs_probe(args.dir)

    file_size = args.size_mib << 20
    buf_size = args.buf_mib << 20

    if args.bench or args.write_bench:
        tmp_ctx = None
        if args.target and not args.write_bench:
            target_path = args.target
            tmp_dir = ""
        else:
            tmp_ctx = tempfile.TemporaryDirectory(
                prefix="fst_dmabuf_bench_", dir=args.dir
            )
            tmp_dir = tmp_ctx.name
            target_path = args.target or os.path.join(tmp_dir, "read_bench.bin")
            if not args.target:
                chunk = os.urandom(4 << 20)
                with open(target_path, "wb") as f:
                    rem = file_size
                    while rem > 0:
                        n = min(len(chunk), rem)
                        f.write(chunk[:n])
                        rem -= n
                    f.flush()
                    os.fsync(f.fileno())
        try:
            if args.bench:
                flags = os.O_RDONLY | (
                    os.O_DIRECT if (args.direct or args.udmabuf) else 0
                )
                rfd = os.open(target_path, flags)
                configs = [
                    ("python", "python", False, False),
                    ("cpp-coop", "cpp", False, False),
                    ("cpp-defer+fixfd", "cpp", True, True),
                ]
                gil_modes = [False, True] if args.gil else [False]
                try:
                    for gil in gil_modes:
                        print(
                            f"\n=== READ_FIXED (target={target_path}, {args.size_mib} MiB, "
                            f"qd={args.qd}, direct={bool(flags & os.O_DIRECT)}, "
                            f"udmabuf={args.udmabuf}, gil={gil}) ==="
                        )
                        hdr = (
                            f"{'blk_KiB':>8} {'mode':<16} {'wall_ms':>9} {'GiB/s':>8} "
                            f"{'kIOPS':>8} {'cpu_ms':>8} {'gil_kops':>9}"
                        )
                        print(hdr)
                        print("-" * len(hdr))
                        for blk_kib in args.block_kib:
                            blk = blk_kib << 10
                            if blk > buf_size:
                                continue
                            for label, backend, defer, fixfd in configs:
                                walls, cpus, gils = [], [], []
                                nops, tot = 0, 0
                                for _ in range(args.repeat):
                                    w, c, nops, tot, g = run_read_pass(
                                        backend,
                                        rfd,
                                        file_size,
                                        buf_size,
                                        blk,
                                        args.qd,
                                        args.udmabuf,
                                        defer,
                                        fixfd,
                                        gil,
                                    )
                                    walls.append(w)
                                    cpus.append(c)
                                    gils.append(g)
                                med_w = statistics.median(walls)
                                med_c = statistics.median(cpus)
                                med_g = statistics.median(gils)
                                gibps = (tot / (1 << 30)) / med_w
                                kiops = (nops / 1000.0) / med_w
                                gil_rate = (med_g / 1000.0) / med_w if gil else 0.0
                                print(
                                    f"{blk_kib:>8} {label:<16} {med_w*1000:>9.2f} "
                                    f"{gibps:>8.2f} {kiops:>8.1f} {med_c*1000:>8.2f} "
                                    f"{gil_rate:>9.1f}"
                                )
                finally:
                    os.close(rfd)
            if args.write_bench:
                assert tmp_dir
                run_write_bench(
                    tmp_dir,
                    file_size,
                    buf_size,
                    [b for b in args.block_kib if b >= 64],
                    args.qd,
                    args.repeat,
                    args.udmabuf,
                )
        finally:
            if tmp_ctx is not None:
                tmp_ctx.cleanup()


if __name__ == "__main__":
    main()
