"""Build layout-specific TP2 resources from a locally exported, signed core."""

from pathlib import Path
import collections, re, subprocess, tempfile
import numpy as np
from verify_graphs import c, args, records, packed
from kernels.pack_head import pack


def byptr(rank):
    blob = subprocess.run(
        ["zstd", "-dc"],
        input=rank.compressed_prepared_weights.zstd,
        check=True,
        stdout=subprocess.PIPE,
    ).stdout
    views = c.PreparedWeightCatalog.FromString(blob).views
    return {rank.allocations[v.allocation].address + v.offset: v for v in views}


def head(source, rank):
    view = next(x for x in byptr(rank).values() if x.name == "weights.lm_head")
    assert tuple(view.shape) == (131072, 3072) and view.nbytes == 131072 * 3072 * 2
    init = next(
        i
        for i in rank.initializers
        if i.allocation == rank.allocations[view.allocation].name
        and i.destination_offset <= view.offset
        and i.destination_offset + i.source.slice.nbytes >= view.offset + view.nbytes
    )
    part = init.source.slice
    loc = source.locations[part.payload_id]
    data = source.read(source.root / loc.file, loc.tensor, part)
    return np.frombuffer(
        data,
        dtype="<u2",
        count=view.nbytes // 2,
        offset=view.offset - init.destination_offset,
    ).reshape(131072, 3072)


def put(k, i, x):
    a = k.arguments[i]
    a.data = x.to_bytes(len(a.data), "little")


def fold(source, rank, g):
    arr = list(records(source.resource(rank, g.resource), g))
    ns = arr[: g.node_count]
    es = arr[g.node_count :]
    a = next(v for v in rank.allocations if v.nbytes == 1482686464)
    assert a.nbytes == 1482686464
    tmp = a.address + 256 * 1024**2
    out = set()
    chains = 0
    tiles = None
    hits = 0

    def symbol(i):
        return (
            rank.functions[ns[i].kernel.function].symbol
            if ns[i].HasField("kernel")
            else ""
        )

    for i, n in enumerate(ns):
        if "_sm89_paged_supertile_persistent_kernel" not in symbol(i):
            continue
        k = n.kernel
        v = args(k)
        j = v[11] // 512
        z = ns[i + 1].kernel
        w = args(z)
        assert "DSATiledTopkKernel" in symbol(i + 1)
        if tiles is None:
            tiles = v[10] // 512
        assert (
            tiles in (16, 32)
            and v[11] == 512 * j
            and v[9] == v[10] == 512 * tiles
            and v[14] == 64
            and v[6] == w[0] == a.address + 2048
        )
        assert (
            w[11:19] == [64, 0, 32, 512, 2048, j * 32768, 32768, j * 32768]
            and w[9] <= 32
        )
        assert w[3] == w[5] and w[4] == w[6] and w[3] != tmp and w[4] != tmp
        assert j == hits % tiles
        hits += 1
        if j == 0:
            chains += 1
        # Preserve first and last four tiles per rank. Coalesce groups of eight inside.
        if 4 <= j < tiles - 4:
            if (j - 4) % 8:
                out.update([i, i + 1])
            else:
                put(k, 6, tmp)
                put(k, 14, 512)
                put(z, 0, tmp)
                put(z, 11, 512)
                put(z, 17, 262144)
        if n.kernel.grid[0] > 32:
            raise ValueError(g.name)
    assert (
        chains == 8 + int(g.name[-1]) - 1
        and hits == tiles * chains
        and len(out) == 14 * ((tiles - 8) // 8) * chains
    )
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


def score(source, rank):
    changes = {}
    for g in rank.graphs:
        if re.fullmatch("speculative[12468]x[1234]", g.name):
            changes[g.resource] = fold(source, rank, g)
    print("DSA", rank.rank, len(changes))
    assert len(changes) == 20
    return changes


def comm(source, rank, changes, kernels):
    j = len(rank.resources)
    res = rank.resources.add()
    res.CopyFrom(rank.resources[0])
    res.resource_id = 30000 + rank.rank * 1000 + j
    rank.modules.add(name="nemo-ll", cubin=j)
    buf = (kernels / f"ll{rank.rank}.cubin").read_bytes()
    ref = next(
        x
        for x in rank.functions
        if "_OneshotLaunch" in x.symbol and x.symbol.encode() in buf
    )
    assert ref.symbol.encode() in buf and buf[:4] == b"\x7fELF"
    changes[j] = buf
    fid = len(rank.functions)
    fn = rank.functions.add()
    fn.CopyFrom(ref)
    fn.module = "nemo-ll"
    count = 0
    for g in rank.graphs:
        if not g.name.startswith("speculative"):
            continue
        arr = list(
            records(changes.get(g.resource, source.resource(rank, g.resource)), g)
        )
        used = set()
        for n in arr[: g.node_count]:
            if not n.HasField("kernel"):
                continue
            k = n.kernel
            if "_OneshotLaunch" in rank.functions[k.function].symbol:
                v = args(k)
                assert v[2] == v[3] and v[6:8] == [196608] * 2 and v[5] <= v[6]
                if v[5] in (2,) or v[5] % 96 or v[5] > 1536:
                    continue
                assert rank.functions[k.function].symbol == ref.symbol and list(
                    fn.parameter_sizes
                ) == [len(x.data) for x in k.arguments]
                k.function = fid
                k.grid[0] = min(24, (2 * v[5] + 255) // 256)
                k.block[0] = 256
                g.min_compute_sms = max(g.min_compute_sms, k.grid[0])
                used.add(fid)
                count += 1
        used.update(
            n.kernel.function for n in arr[: g.node_count] if n.HasField("kernel")
        )
        assert used - {fid} <= set(g.functions)
        del g.functions[:]
        g.functions.extend(sorted(used))
        changes[g.resource] = b"".join(packed(arr))
    print("LL", rank.rank, count)


def build(source, rank, locations, dest, write, digest, kernels):
    changes = score(source, rank)
    comm(source, rank, changes, kernels)
    with tempfile.TemporaryDirectory(dir=dest) as temporary:
        root = Path(temporary) / "packed"
        pack(head(source, rank), root)
        return attach(rank, locations, dest, write, digest, kernels, root, changes)


def attach(rank, locations, dest, write, digest, kernels, root, changes):
    a = next(x for x in rank.allocations if x.nbytes > 25 * 1024**3)
    reserve = next(z for z in rank.reservations if z.address == a.address)
    extra = b""
    addr = {}
    for part in ["normal", "exception", "four"]:
        addr[part] = a.address + a.nbytes + len(extra)
        chunk = (root / part).read_bytes()
        extra += chunk + bytes((-len(chunk)) % 4096)
    assert len(extra) < 800 * 2**20
    p = digest(extra)
    file = f"weights/tp2/rank-{rank.rank}/newheads.safetensors"
    (dest / file).parent.mkdir(parents=True, exist_ok=True)
    write(
        dest / file,
        {
            "__metadata__": {"format": "flare-payload"},
            "flare.payload": dict(
                dtype="U8", shape=[len(extra)], data_offsets=[0, len(extra)]
            ),
        },
        4096,
        extra,
    )
    locations.locations.add(payload_id=p, file=file, tensor="flare.payload")
    rank.payloads.add(id=p, nbytes=len(extra))
    init = rank.initializers.add()
    init.CopyFrom(rank.initializers[0])
    init.allocation = a.name
    init.destination_offset = a.nbytes
    init.source.slice.payload_id = p
    init.source.slice.offset = 0
    init.source.slice.nbytes = len(extra)
    a.nbytes += (len(extra) + 2097151) // 2097152 * 2097152
    reserve.nbytes = 32 * 1024**3
    assert a.nbytes <= reserve.nbytes
    assert reserve.address + reserve.nbytes <= min(
        j.address for j in rank.reservations if j.address > a.address
    )
    j = len(rank.resources)
    res = rank.resources.add()
    res.CopyFrom(rank.resources[0])
    res.resource_id = 31000 + rank.rank * 1000 + j
    rank.modules.add(name="packedheads", cubin=j)
    changes[j] = (kernels / "nv.cubin").read_bytes()
    start = len(rank.functions)
    for sym in ["draft", "main1", "main2", "main3", "main4"]:
        assert sym.encode() in changes[j]
        rank.functions.add(
            module="packedheads",
            symbol=sym,
            parameter_sizes=[8] * (3 if sym == "draft" else 4),
        )
    v = byptr(rank)
    for g in rank.graphs:
        if not g.name.startswith("speculative1x"):
            continue
        rows = int(g.name[-1])
        arr = list(records(changes[g.resource], g))
        ns = arr[: g.node_count]
        nmain = ndraft = 0
        for n in ns:
            if not n.HasField("kernel"):
                continue
            k = n.kernel
            x = args(k)
            if len(x) < 4 or x[1] not in v:
                continue
            if v[x[1]].name == "weights.lm_head":
                assert (
                    x[4:] == [rows, 3072, 3072, 131072, 1, 1, 2, 1065353216]
                    and "SmallNGemvKernel" in rank.functions[k.function].symbol
                )
                vals = [addr["normal"], addr["exception"], x[0], x[3]]
                nmain += 1
                k.function = start + rows
                k.block[:] = [128, 1, 1]
            elif v[x[1]].name.endswith("mtp.draft_head.weight.values"):
                assert (
                    x[6:] == [1, 3072, 0]
                    and "MXFP8Multi" in rank.functions[k.function].symbol
                )
                vals = [addr["four"], x[0], x[3]]
                ndraft += 1
                k.function = start
                k.block[:] = [192, 1, 1]
            else:
                continue
            assert all(not z.relocations for z in k.arguments)
            del k.arguments[:]
            for num in vals:
                k.arguments.add(data=num.to_bytes(8, "little"))
            k.grid[:] = [131072, 1, 1]
            k.shared = 0
        assert (nmain, ndraft) == (1, rows - 1)
        del g.functions[:]
        g.functions.extend(
            sorted({n.kernel.function for n in ns if n.HasField("kernel")})
        )
        changes[g.resource] = b"".join(packed(arr))

    return changes
