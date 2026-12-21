"""Replay the single-request score fusion entirely in memory on local cores."""

import collections
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import sys

import core_pb2 as c
import runtime_core_pb2 as rt

if not __debug__:
    raise RuntimeError("Assertions must be enabled for graph validation")


class Core:
    def __init__(self, directory):
        self.root = Path(directory).resolve()
        model = self.root / "model.safetensors"
        self.manifest = c.ProtectedCore.FromString(self.read(model, "flare.manifest"))
        self.locations = {
            x.payload_id: x
            for x in c.LocationSet.FromString(
                self.read(model, "flare.locations")
            ).locations
        }
        self.ranks = [c.RankBody.FromString(x.body) for x in self.manifest.ranks]
        assert [r.rank for r in self.ranks] == [0, 1]

    def read(self, path, tensor, stored=None):
        assert self.root in path.resolve().parents
        with path.open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            assert 0 < size <= 100_000_000
            start, end = json.loads(f.read(size))[tensor]["data_offsets"]
            if stored is not None:
                assert stored.offset + stored.nbytes <= end - start
                start += stored.offset
                end = start + stored.nbytes
            f.seek(start, 1)
            data = f.read(end - start)
            assert len(data) == end - start
            return data

    def resource(self, rank, index):
        res = rank.resources[index]
        stored = res.stored
        loc = self.locations[stored.payload_id]
        data = self.read(self.root / loc.file, loc.tensor, stored)
        raw = subprocess.run(
            ["zstd", "-dc"], input=data, stdout=subprocess.PIPE, check=True
        ).stdout
        assert len(raw) == res.decoded_nbytes
        return raw


def args(k):
    return [int.from_bytes(a.data[:8], "little") for a in k.arguments]


def records(blob, g):
    p = 0
    for typ, n in ((rt.Node, g.node_count), (rt.Edge, g.edge_count)):
        for j in range(n):
            l = struct.unpack_from("<I", blob, p)[0]
            p += 4
            yield typ.FromString(blob[p : p + l])
            p += l
    assert p == len(blob)


def packed(seq):
    for x in seq:
        b = x.SerializeToString()
        yield struct.pack("<I", len(b)) + b


def put(k, i, x):
    a = k.arguments[i]
    n = min(len(a.data), 8)
    a.data = x.to_bytes(n, "little") + a.data[n:]


def fold(source, rank, g):
    arr = list(records(source.resource(rank, g.resource), g))
    ns = arr[: g.node_count]
    es = arr[g.node_count :]
    a = next(v for v in rank.allocations if v.nbytes == 1482686464)
    tmp = a.address + 256 * 1024**2
    out = set()
    chains = 0

    def symbol(i):
        return (
            rank.functions[ns[i].kernel.function].symbol
            if ns[i].HasField("kernel")
            else ""
        )

    for i, n in enumerate(ns):
        if not n.HasField("kernel"):
            continue
        if any(tmp <= x < tmp + 64 * 1024**2 for x in args(n.kernel)):
            assert "supertile" in symbol(i) or "DSATiledTopk" in symbol(i)
    for i, n in enumerate(ns):
        if i in out or "_sm89_paged_supertile_persistent_kernel" not in symbol(i):
            continue
        first = args(n.kernel)
        assert first[11] == 0
        chains += 1
        for j, p in enumerate([0, 512, 1024, 1536, 2048, 6144, 6656, 7168, 7680]):
            idx = i + 2 * j
            assert symbol(idx) == symbol(i) and "DSATiledTopkKernel" in symbol(idx + 1)
            k = ns[idx].kernel
            z = ns[idx + 1].kernel
            v = args(k)
            w = args(z)
            assert all(v[u] == first[u] for u in range(len(v)) if u not in (6, 11, 14))
            assert (
                v[11] == p
                and v[14] == (512 if j == 4 else 64)
                and v[9:11] == [8192] * 2
            )
            assert v[6] == w[0] and w[11:19] == [
                v[14],
                0,
                32,
                512,
                2048,
                p * 64,
                v[14] * 512,
                p * 64,
            ]
            assert w[9] == k.grid[0] <= 4 and w[3:5] == w[5:7]
            put(z, 0, tmp + p * 64 * 32 * 4)
            if j:
                out.add(idx)
            else:
                put(k, 6, tmp)
                put(k, 14, 1024)
                k.grid[1] = 512 // k.grid[0]
    assert chains == 7 + int(g.name[-1]) and len(out) == chains * 8
    back = collections.defaultdict(list)
    forward = collections.defaultdict(list)
    for e in es:
        back[e.destination].append(e)
        forward[e.source].append(e)
    for i in out:
        assert (
            len(back[i]) == len(forward[i]) == 1
            and not any(back[i][0].data)
            and not any(forward[i][0].data)
        )
    mapping = {
        old: new for new, old in enumerate(j for j in range(len(ns)) if j not in out)
    }
    edges = []
    for e in es:
        if e.destination in out:
            continue
        s = e.source
        while s in out:
            s = back[s][0].source
        e.source = mapping[s]
        e.destination = mapping[e.destination]
        edges.append(e)
    kept = [ns[j] for j in mapping]
    assert len(edges) == g.edge_count - len(out)
    g.node_count = len(kept)
    g.edge_count = len(edges)
    return b"".join(packed(kept + edges))


def replay(
    source,
    rank,
    merge_digest="f180b1894737dcaebc7fc930461e9474aa61c0d22b361cdd32e0e39c41c65ad5",
):
    changes = {
        g.resource: fold(source, rank, g)
        for g in rank.graphs
        if re.fullmatch("speculative1x[1-4]", g.name)
    }
    assert len(changes) == 4
    idx, fn = next(
        (i, v)
        for i, v in enumerate(rank.functions)
        if v.symbol == "merge2" and v.module == "rankmerge"
    )
    mod = next(m for m in rank.modules if m.name == fn.module)
    assert hashlib.sha256(source.resource(rank, mod.cubin)).hexdigest() == merge_digest
    for g in rank.graphs:
        if g.resource not in changes:
            continue
        arr = list(records(changes[g.resource], g))
        cnt = 0
        for n in arr[: g.node_count]:
            if not n.HasField("kernel"):
                continue
            k = n.kernel
            if rank.functions[k.function].symbol != "_merge_owned_topk_kernel":
                continue
            assert (
                list(k.block) == [256, 1, 1]
                and 1 <= k.grid[0] <= 4
                and k.shared == 4096
                and args(k)[6:9] == [4096, 2048, 2048]
            )
            k.function = idx
            k.shared = 0
            cnt += 1
        assert cnt == 7 + int(g.name[-1])
        del g.functions[:]
        g.functions.extend(
            sorted(
                {n.kernel.function for n in arr[: g.node_count] if n.HasField("kernel")}
            )
        )
        changes[g.resource] = b"".join(packed(arr))
    return changes


def verify(source, target, module=None):
    for rank, expected in zip(source.ranks, target.ranks, strict=True):
        changes = (
            replay(source, rank)
            if module is None
            else replay(source, rank, hashlib.sha256(module.read_bytes()).hexdigest())
        )
        assert rank.graphs == expected.graphs
        for g in rank.graphs:
            blob = changes.get(g.resource)
            if blob is None:
                blob = source.resource(rank, g.resource)
            assert blob == target.resource(expected, g.resource), (rank.rank, g.name)
        print(
            "rank",
            rank.rank,
            "matched",
            len(rank.graphs),
            "graphs including",
            len(changes),
            "rewrites",
        )


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        sys.exit(
            "usage: verify_graphs.py SOURCE_DIRECTORY TARGET_DIRECTORY [LOCAL_MERGE_CUBIN]"
        )
    verify(
        Core(sys.argv[1]),
        Core(sys.argv[2]),
        Path(sys.argv[3]) if len(sys.argv) == 4 else None,
    )
