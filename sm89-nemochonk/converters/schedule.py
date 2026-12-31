"""Split expert work and overlap independent projection, scoring and recurrent branches.
Rebuild a topological order after editing the captured dependency graph."""

from collections import defaultdict, Counter


def schedule(rank, g, raw, off, ns, syms, rt, encoded):
    # E is the revised edge set. A and Z keep the original input/output lists
    # so layout checks still refer to the captured graph while we edit it.
    E = set()
    A = defaultdict(list)
    Z = defaultdict(list)
    for _ in range(g.edge_count):
        size = int.from_bytes(raw[off : off + 4], "little")
        off += 4
        e = rt.Edge.FromString(raw[off : off + size])
        off += size
        assert e.data == bytes(8) and e.source < e.destination
        E.add((e.source, e.destination))
        A[e.destination].append(e.source)
        Z[e.source].append(e.destination)
    assert len(E) == g.edge_count and off == len(raw)

    def read(i, j):
        a = ns[i].kernel.arguments[j]
        assert len(a.data) == 8 and (not a.relocations)
        return int.from_bytes(a.data, "little")

    def alloc(p):
        return next(
            (a.name for a in rank.allocations if a.address <= p < a.address + a.nbytes),
            None,
        )

    counts = Counter()
    for i, s in enumerate(syms):
        if "Sm89PrefillFc1" not in s:
            continue
        j = i - 8
        assert "bf16" in syms[j] and "_route_topk" in syms[j + 1]
        assert syms[j + 2 : j + 5] == ["_quant_k128_bf16_kernel"] * 2 + [
            "_gemm_k128_fp8_kernel"
        ]
        assert (
            "MXFP8RowsQuant" in syms[j + 5]
            and "elementwise" in syms[j + 6]
            and ("Sm89RouteGroup" in syms[j + 7])
        )
        assert all((A[v] == [v - 1] and Z[v - 1] == [v] for v in range(j + 1, i + 1)))
        assert read(j + 2, 0) == read(j - 1, 9)
        assert alloc(read(j + 6, 2)) == "device-134"
        assert read(j + 6, 2) == read(i + 2, 1)
        assert read(j + 6, 2) > read(j + 5, 3) + 150 * 2**20
        E.remove((j + 1, j + 2))
        E.remove((j + 5, j + 6))
        for p in A[j]:
            E.add((p, j + 2))
            E.add((p, j + 6))
        E.add((j + 1, j + 7))
        E.add((j + 5, j + 7))
        counts["moe"] += 1
    assert counts["moe"] == 28
    slab = next((a for a in rank.allocations if a.name == "device-133"))
    for i, s in enumerate(syms):
        if "PrologueKernel" not in s or "gdp" not in s:
            continue
        assert all(("PrepareKernel" in syms[i + j] for j in (1, 3))) and all(
            ("RecurrenceKernel" in syms[i + j] for j in (2, 4))
        )
        assert all((A[i + j] == [i + j - 1] for j in (1, 2, 3, 4)))
        for j in [1, 2, 3, 4]:
            r = ns[i + j].kernel
            assert int.from_bytes(r.arguments[19].data, "little") == int(j >= 3)
            for a in [9, 10] if j % 2 else [10]:
                v = read(i + j, a)
                assert v - slab.address == 12288
                if j >= 3:
                    r.arguments[a].data = (v + 128 * 2**20).to_bytes(8, "little")
        E.remove((i + 2, i + 3))
        E.add((i + 1, i + 3))
        E.add((i + 2, i + 4))
        counts["gdp"] += 1
    assert counts["gdp"] == 32, counts

    def adv(arg, d):
        assert not arg.relocations and len(arg.data) >= 8
        arg.data = (int.from_bytes(arg.data[:8], "little") + d).to_bytes(
            8, "little"
        ) + arg.data[8:]

    def num(arg, n):
        assert len(arg.data) == 4
        arg.data = n.to_bytes(4, "little")

    for i, s in enumerate(syms):
        if s != "_sm89_contiguous_logits_persistent_kernel":
            continue
        nq = 512
        nt = 3
        if int.from_bytes(ns[i + 1].kernel.arguments[16].data, "little") >= 32768 * nt:
            continue
        assert A[i] == [i - 1] and Z[i] == [i + 1] and (Z[i + 1] == [i + 2])
        prev = i - 1
        E.remove((i + 1, i + 2))
        a0 = ns[i]
        b0 = ns[i + 1]
        assert list(a0.kernel.grid) == [512, 8, 1] and list(b0.kernel.grid) == [
            8192,
            1,
            1,
        ]
        for t in range(0, 8192, nq):
            nq = min(nq, 8192 - t)
            na = rt.Node()
            na.CopyFrom(a0)
            nb = rt.Node()
            nb.CopyFrom(b0)
            x = na.kernel
            y = nb.kernel
            x.grid[:] = [nq // 16, 32, 1]
            assert nq == 512 and list(x.block) == [128, 1, 1]
            x.function = next(
                (t for (t, f) in enumerate(rank.functions) if f.module == "score2")
            )
            x.grid[:] = [16, 16, 1]
            x.shared = 28928
            y.grid[0] = nq
            for idx, d in [(0, 512), (1, 16), (4, 4), (5, 4)]:
                adv(x.arguments[idx], t * d)
            num(x.arguments[10], nq)
            for idx in [1, 2, 7]:
                adv(y.arguments[idx], t * 4)
            for idx in [3, 4, 5, 6]:
                adv(y.arguments[idx], t * 8192)
            num(y.arguments[9], nq)
            if t == 0:
                ns[i] = na
                ns[i + 1] = nb
                prev = i + 1
            else:
                at = len(ns)
                ns.extend([na, nb])
                E.add((prev, at))
                E.add((at, at + 1))
                prev = at + 1
        E.add((prev, i + 2))
        counts["l2"] += 1
    assert counts["l2"] == 8 * nt
    g.node_count = len(ns)
    for i, s in enumerate(syms):
        if s != "_wide_write_read_rms_norm_kernel":
            continue
        for x in Z[i]:
            if not syms[x].startswith("_mxfp8_to_rowwise_1pass"):
                continue
            w = x + 1
            assert syms[w] == syms[x] and alloc(read(w, 0)) == "device-135"
            assert A[w] == [x] and Z[w] == [w + 1] and ns[w + 1].HasField("memset")
            assert (
                alloc(read(w, 3)) == "device-124" and read(w, 3) - read(x, 3) == 32768
            )
            assert (
                alloc(read(w, 2)) != alloc(read(x, 2))
                or read(w, 2) - read(x, 2) == 24 * 2**20
            )
            z = i
            src = z - 1
            if "FlagLaunch" in syms[z - 1]:
                assert ns[z - 21].HasField("copy") and ns[z - 21].copy.nbytes == 6488064
                src = z - 17
            E.remove((x, w))
            E.add((src, w))
            E.add((x, w + 1))
            counts["early"] += 1
    assert counts["early"] == 72, counts
    for i, s in enumerate(syms):
        if s != "_wide_write_read_rms_norm_kernel":
            continue
        z = i
        if "FlagLaunch" not in syms[z - 1]:
            continue
        assert all(("DequantStoreLaunch" in syms[z - j] for j in (12, 11, 7, 3)))
        assert A[i] == [i - 1] and all((read(i, j) == read(i, 0) for j in [14, 17]))
        assert list(ns[i].kernel.grid) == [8192, 1, 1]
        src = ns[i]
        assert [
            int.from_bytes(src.kernel.arguments[j].data, "little")
            for j in range(18, 23)
        ] == [8192, 9216, 3072, 9216, 3072]
        seen = set()
        act = next(
            (x for x in Z[i] if syms[x] == "_mxfp8_to_rowwise_1pass_kernel"), None
        )
        if act is not None:
            assert read(act, 0) == read(i, 4) and read(act, 1) == read(i, 6)
            assert list(ns[act].kernel.grid) == [8192, 1, 1]
            assert read(act, 2) != read(act + 1, 2)
            act_ref = ns[act]
            counts["normact"] += 1
        else:
            act = None
        for back in [12, 11, 7, 3]:
            t = (read(z - back, 0) - read(i, 13)) // 6144
            assert (
                t in [0, 2048, 4096, 6144]
                and t not in seen
                and (read(z - back, 0) == read(i, 13) + t * 6144)
            )
            seen.add(t)
            op = rt.Node()
            op.CopyFrom(src)
            r = op.kernel
            r.grid[0] = 2048
            for p, sz in [
                (0, 18432),
                (3, 6144),
                (4, 3072),
                (5, 96),
                (6, 96),
                (9, 6144),
                (13, 6144),
                (17, 18432),
            ]:
                if p not in [0, 17] and read(i, p) == read(i, 0):
                    continue
                r.arguments[p].data = (read(i, p) + t * sz).to_bytes(8, "little")
            r.arguments[18].data = (2048).to_bytes(4, "little")
            start = z - back
            if back == 3:
                ns[i] = op
            else:
                u = len(ns)
                ns.append(op)
                E.add((start, u))
                E.add((u, i))
            if act:
                step = rt.Node()
                step.CopyFrom(act_ref)
                step.kernel.grid[0] = 2048
                for p, sz in enumerate([3072, 96, 3072, 4]):
                    step.kernel.arguments[p].data = (read(act, p) + t * sz).to_bytes(
                        8, "little"
                    )
                step.kernel.arguments[4].data = (2048).to_bytes(4, "little")
                if back == 3:
                    ns[act] = step
                else:
                    qid = len(ns)
                    ns.append(step)
                    E.add((u, qid))
                    E.add((qid, act))
        counts["wide"] += 1
    assert counts["wide"] == 44
    g.node_count = len(ns)

    def addu(k, z):
        data = k.data
        assert len(data) >= 8 and (not k.relocations)
        k.data = (int.from_bytes(data[:8], "little") + z).to_bytes(8, "little") + data[
            8:
        ]

    for i, s in enumerate(syms):
        if "Sm89PrefillFc1" not in s:
            continue
        assert (
            "Sm89RouteGroup" in syms[i - 1]
            and "Sm89PrefillFc2" in syms[i + 1]
            and ("Sm89CastF32Out" in syms[i + 2])
        )
        j = next(
            (
                v - 1
                for v in range(i + 3, len(ns))
                if ns[v].HasField("copy") and ns[v].copy.nbytes == 6488064
            )
        )
        k = next((v - 1 for v in range(j + 23, j + 36) if ns[v].HasField("copy")))
        assert ns[k + 1].copy.nbytes == 6488064
        h = rt.Node()
        h.kernel.function = len(rank.functions) - 1
        h.kernel.grid[:] = [1, 1, 1]
        h.kernel.block[:] = [32, 1, 1]
        h.kernel.arguments.extend(ns[i - 1].kernel.arguments[4:6])
        assert (
            read(i - 1, 4) == read(i, 8) == read(i + 1, 9)
            and int.from_bytes(h.kernel.arguments[1].data[:8], "little")
            == read(i, 8) + 16
        )
        h.kernel.arguments[1].data = h.kernel.arguments[1].data[:8]
        E.remove((i - 1, i))
        E.remove((i, i + 1))
        E.remove((i + 1, i + 2))
        v = len(ns)
        ns.append(h)
        E.add((i - 1, v))
        for m, at in [(i, j), (i + 1, k)]:
            mi = 7 + (m - i)
            assert list(ns[m].kernel.grid) == [16 if m == i else 6, 1791, 1]
            assert (
                ns[m].kernel.arguments[mi].data[:8]
                == ns[i - 1].kernel.arguments[3].data
            )
            src = ns[m]
            width = 256
            for t in range(1792 // width):
                o = rt.Node()
                o.CopyFrom(src)
                q = o.kernel
                q.grid[1] = min(width, 1791 - width * t)
                addu(q.arguments[mi], t * width * 67 * 4)
                addu(q.arguments[mi + 1], 16 + t * 16)
                u = m if not t else len(ns)
                if t:
                    ns.append(o)
                else:
                    ns[m] = o
                E.add((v, u))
                v = u
                ahead = 2 if m == i and "RecurrenceKernel" in syms[i + 14] else 0
                if t == ahead:
                    E.add((at + 5, u))
                if t == 0 and ahead:
                    assert "PrepareKernel" in syms[i + 13]
                    E.add((i + 13, u))
                    counts["ahead"] += 1
        E.add((v, i + 2))
        counts["cut"] += 1
    assert counts["cut"] == 28
    g.node_count = len(ns)
    # Remap node indices once, after all inserted dependency edges are known.
    import heapq

    P = Counter((b for (a, b) in E))
    L = defaultdict(list)
    for a, b in E:
        L[a].append(b)
    q = [i for i in range(len(ns)) if not P[i]]
    h = []
    while q:
        v = heapq.heappop(q)
        h.append(v)
        for w in L[v]:
            P[w] -= 1
            if not P[w]:
                heapq.heappush(q, w)
    assert len(h) == len(ns)
    ix = {k: i for (i, k) in enumerate(h)}
    ns = [ns[i] for i in h]
    E = {(ix[a], ix[b]) for (a, b) in E}
    print(dict(counts))
    pairs = sorted(E, key=lambda e: (e[1], e[0]))
    assert all((u < v for (u, v) in pairs))
    g.edge_count = len(E)
    return b"".join((encoded(n) for n in ns)) + b"".join(
        (encoded(rt.Edge(source=u, destination=v, data=bytes(8))) for (u, v) in pairs)
    )
