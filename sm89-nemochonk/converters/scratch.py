import numpy as np

MB = 2**20


def move(rank, read_res, rt, encoded):
    buffers = {a.name: a for a in rank.allocations}
    big = buffers["device-134"]
    src = [buffers["device-126"], buffers["device-127"]]
    assert [a.nbytes // MB for a in src] == [24, 20] and big.nbytes >= 190 * MB
    for z in rank.initializers:
        if z.allocation == big.name:
            assert z.destination_offset + z.source.slice.nbytes <= 8 * MB
    for a in src:
        assert rank.SerializeToString().count(a.name.encode()) == 1

    def refs(buf, a):
        if len(buf) < 8:
            return []
        x = np.ndarray(len(buf) - 7, "<u8", buffer=buf, strides=(1,))
        return np.flatnonzero((x >= a.address) & (x < a.address + a.nbytes)).tolist()

    changes = {}
    for g in rank.graphs:
        r = read_res(rank, g.resource)
        assert all(a.name.encode() not in r for a in src)
        total = sum(len(refs(r, a)) for a in src)
        if total == 0:
            continue
        assert g.name in ("prefill8192", "prefill6144", "prefill4096") and total == 112
        ns = []
        off = 0
        for _ in range(g.node_count):
            n = int.from_bytes(r[off : off + 4], "little")
            off += 4
            ns.append(rt.Node.FromString(r[off : off + n]))
            off += n
        edges = set()
        cursor = off
        for _ in range(g.edge_count):
            sz = int.from_bytes(r[cursor : cursor + 4], "little")
            cursor += 4
            e = rt.Edge.FromString(r[cursor : cursor + sz])
            cursor += sz
            edges.add((e.source, e.destination))
        syms = [
            rank.functions[n.kernel.function].symbol if n.HasField("kernel") else ""
            for n in ns
        ]
        casts = [i for i, s in enumerate(syms) if "Sm89CastF32Out" in s]
        assert len(casts) == 28
        allowed = set()
        count = 0
        for t, j in enumerate(casts):
            assert "MXFP8RowsQuant" in syms[j - 5] and "Sm89PrefillFc1" in syms[j - 2]
            assert syms[j - 8 : j - 5] == ["_quant_k128_bf16_kernel"] * 2 + [
                "_gemm_k128_fp8_kernel"
            ]
            assert all((k, k + 1) in edges for k in range(j - 10, j))
            if t:
                assert (casts[t - 1], j - 10) in edges
            allowed.update(range(j - 5, j + 1))
            for i in range(j - 8, j - 5):
                for arg in ns[i].kernel.arguments:
                    for a, offset in zip(src, (32, 56)):
                        for x in refs(arg.data, a):
                            assert len(arg.data) == 8 and x == 0 and not arg.relocations
                            p = int.from_bytes(arg.data, "little") - a.address
                            arg.data = (big.address + offset * MB + p).to_bytes(
                                8, "little"
                            )
                            count += 1
        assert count == total
        for i, node in enumerate(ns):
            if i not in allowed and i not in {j - k for j in casts for k in (6, 7, 8)}:
                assert (
                    not refs(node.SerializeToString(), big)
                    and big.name.encode() not in node.SerializeToString()
                )
        out = b"".join(encoded(x) for x in ns) + r[off:]
        assert all(not refs(out, a) for a in src)
        changes[g.resource] = out
        print(g.name, count)
    assert len(changes) == 3
    for a in src:
        rank.allocations.remove(a)
    return changes
