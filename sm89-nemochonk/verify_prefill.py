"""Check the C to C-FADR2 graph rewrite using the target's kernel declarations."""

import sys
from verify_graphs import Core, rt, args, records, packed


def pipeline(rank, g, arr):
    ns = arr[: g.node_count]
    es = arr[g.node_count :]

    def sym(n):
        return (
            rank.functions[n.kernel.function]
            .symbol.split("_object_at")[0]
            .split("_")[-1]
            if n.HasField("kernel")
            else "copy"
        )

    ix = [
        i
        for i, n in enumerate(ns)
        if sym(n) == "QuantLaunch" and sym(ns[i + 5]) == "QuantLaunch"
    ]
    assert len(ix) == 101
    edges = {(e.source, e.destination): e for e in es}
    for i in ix:
        assert [sym(ns[i + j]) for j in range(10)] == [
            "QuantLaunch",
            "copy",
            "FlagLaunch",
            "FlagLaunch",
            "DequantAddQuantLaunch",
        ] * 2

        def ar(j):
            return args(ns[i + j].kernel)

        size = ns[i + 1].copy.nbytes
        assert all(ns[i + x].copy.nbytes == size for x in [6, 12, 16])
        assert len(set(ar(j)[0] for j in [2, 7, 13, 17])) == 4
        assert len(set(ar(j)[0] for j in [3, 8, 14, 18])) == 4
        # disjoint quantized sends, receives, output scratch and BF16 halves
        for off in [0, 5]:
            q, d = ar(off), ar(off + 4)
            assert q[3] == d[6] and q[3] * 132 == size, (q, d, size)
            assert q[2] - q[1] == d[3] - d[2] == d[5] - d[4] == q[3] * 128
        bufs = sorted(
            [(ar(j)[1], size) for j in [0, 5]]
            + [(ar(j)[x], size) for j in [4, 9] for x in [2, 4]]
            + [(ar(j)[0], ar(j)[3] * 256) for j in [0, 5]]
            + [(ar(j)[x], ar(j)[6] * 256) for j in [4, 9] for x in [0, 1]]
        )
        assert all(p + n <= q for (p, n), (q, _) in zip(bufs, bufs[1:])), (i, bufs)
        assert all(
            (i + a, i + b) in edges
            for a, b in [
                (1, 6),
                (5, 6),
                (6, 12),
                (9, 16),
                (12, 16),
                (7, 8),
                (4, 5),
                (9, 12),
            ]
        )
        edges[i + 4, i + 5].source = i
        edges[i + 9, i + 12].source = i + 4
        # preserve consumer order and all original signal/wait sequences
        e = rt.Edge()
        e.CopyFrom(edges[i + 5, i + 8])
        e.source = i + 4
        arr.append(e)
    g.edge_count += len(ix)
    return len(ix)


def rewrite(source, rank, target):
    changes = {}
    assert list(rank.functions) == list(target.functions[: len(rank.functions)])
    functions = {
        fn.module: i
        for i, fn in enumerate(target.functions)
        if i >= len(rank.functions)
    }
    assert len(target.functions) == len(rank.functions) + 4 and len(functions) == 4
    assert target.functions[functions["rankmerge"]].symbol == "merge2"
    for g in rank.graphs:
        if g.name not in ("prefill8192", "prefill6144", "prefill4096"):
            continue
        arr = list(records(source.resource(rank, g.resource), g))
        ns = arr[: g.node_count]
        for n in ns:
            if not n.HasField("kernel"):
                continue
            k = n.kernel
            sym = rank.functions[k.function].symbol
            if sym == "_merge_owned_topk_kernel":
                assert (
                    list(k.block) == [256, 1, 1]
                    and list(k.grid) == [256, 1, 1]
                    and k.shared == 4096
                    and args(k)[6:9] == [4096, 2048, 2048]
                )
                k.function = functions["rankmerge"]
                k.shared = 0
            elif "SelectedPositionPagedForwardKernel" in sym:
                assert (
                    list(k.grid) == [256, 1, 1]
                    and list(k.block) == [128, 1, 1]
                    and k.shared == 44864
                    and args(k)[-1] == 1
                )
                k.function = functions["nemoTail"]
                k.shared = 44880
            elif "Sm89PrefillFc2Kernel" in sym:
                assert (
                    k.grid[0] == 12
                    and k.shared == 12672
                    and list(k.block) == [128, 1, 1]
                )
                k.function = functions["nemoSecond"]
                k.grid[0] = 6
                k.shared = 15936
            elif "Sm89PrefillFc1Kernel" in sym:
                assert (
                    k.grid[0] == 64
                    and k.shared == 11296
                    and list(k.block) == [128, 1, 1]
                )
                k.function = functions["nemoWide"]
                k.grid[0] = 16
                k.shared = 16192
        pipeline(target, g, arr)
        del g.functions[:]
        g.functions.extend(
            sorted({n.kernel.function for n in ns if n.HasField("kernel")})
        )
        changes[g.resource] = b"".join(packed(arr))
    assert len(changes) == 3
    return changes


def verify(source, target):
    for rank, expected in zip(source.ranks, target.ranks, strict=True):
        changes = rewrite(source, rank, expected)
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
    if len(sys.argv) != 3:
        sys.exit("usage: verify_prefill.py SOURCE_DIRECTORY TARGET_DIRECTORY")
    verify(Core(sys.argv[1]), Core(sys.argv[2]))
