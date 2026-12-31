"""Rebuild only the full 8192-token graph from a stock multiD2 export."""

import struct
from verify_graphs import rt
from converters.scratch import move


def encoded(x):
    b = x.SerializeToString()
    return struct.pack("<I", len(b)) + b


def build(source, rank, kernels, stage):
    if stage == "scratch":
        return move(rank, source.resource, rt, encoded)
    if any(f.symbol == "nemo_duo" for f in rank.functions):
        raise ValueError("Use an unmodified multiD2 export without steering nodes")
    changes = {}
    sr = rank
    read_res = source.resource
    for g in rank.graphs:
        if g.name == "prefill8192":
            raw = read_res(rank, g.resource)
            off = 0
            ns = []
            for _ in range(g.node_count):
                sz = int.from_bytes(raw[off : off + 4], "little")
                off += 4
                n = rt.Node()
                n.ParseFromString(raw[off : off + sz])
                off += sz
                ns.append(n)
            syms = [
                rank.functions[n.kernel.function].symbol if n.HasField("kernel") else ""
                for n in ns
            ]

            inds = [
                i
                for (i, s) in enumerate(syms)
                if s == "_clamped_relu2_mxfp8_kernel"
                and ns[i].kernel.arguments[4].data == struct.pack("<I", 2048)
            ]
            assert len(inds) == 28
            fid = ns[inds[0]].kernel.function
            fn = rank.functions[fid]
            md = next((v for v in rank.modules if v.name == fn.module))
            a = rank.resources.add()
            a.CopyFrom(rank.resources[md.cubin])
            a.resource_id = 1571000 + sr.rank
            assert (
                len([r for r in rank.resources if r.resource_id == a.resource_id]) == 1
            )
            j = len(rank.resources) - 1
            changes[j] = (kernels / "fused4.cubin").read_bytes()
            assert b".text.n4_exact" in changes[j]
            mod = rank.modules.add(name="nemo-fp8-exact", cubin=j)
            f = rank.functions.add()
            f.CopyFrom(fn)
            f.symbol = "n4_exact"
            f.module = mod.name
            fidnew = len(rank.functions) - 1
            assert list(f.parameter_sizes) == [8, 8, 8, 8, 4, 4, 4, 4, 8, 8]
            for i in inds:
                k = ns[i].kernel
                post = ns[i + 1].kernel
                assert (
                    k.function == fid
                    and syms[i + 1] == "_mxfp8_to_rowwise_1pass_kernel"
                )
                assert (
                    k.arguments[1] == post.arguments[0]
                    and k.arguments[3] == post.arguments[1]
                )
                assert list(k.grid) == [8192, 2, 1] and list(k.block) == [128, 1, 1]
                assert (
                    post.arguments[5].data == bytes(4)
                    and post.arguments[4].data == k.arguments[5].data
                )
                assert all(
                    (
                        not a.relocations
                        for a in list(k.arguments) + list(post.arguments)
                    )
                )
                k.function = fidnew
                k.grid[1] = 1
                k.shared = 16
                k.arguments[1].CopyFrom(post.arguments[2])
                k.arguments[2].CopyFrom(post.arguments[3])
                ns[i + 1].ClearField("kernel")
                ns[i + 1].empty.SetInParent()
            active = {n.kernel.function for n in ns if n.HasField("kernel")}
            g.functions[:] = [f for f in g.functions if f in active] + [fidnew]
            assert set(g.functions) == active
            print("exact fusion", len(inds))
            fn = rank.functions[ns[452].kernel.function]
            assert "contiguous_logits" in fn.symbol
            md = next((v for v in rank.modules if v.name == fn.module))
            assert list(fn.parameter_sizes) == [8] * 7 + [4] * 4 + [8] * 2
            a = rank.resources.add()
            a.CopyFrom(rank.resources[md.cubin])
            a.resource_id = 1571400 + sr.rank
            j = len(rank.resources) - 1
            changes[j] = (kernels / "score.cubin").read_bytes()
            assert b".text.nscore" in changes[j]
            mod = rank.modules.add(name="score2", cubin=j)
            f = rank.functions.add()
            f.CopyFrom(fn)
            f.symbol = "nscore"
            f.module = mod.name
            g.functions.append(len(rank.functions) - 1)
            fid = ns[436].kernel.function
            fn = rank.functions[fid]
            md = next((v for v in rank.modules if v.name == fn.module))
            a = rank.resources.add()
            a.CopyFrom(rank.resources[md.cubin])
            a.resource_id = 1571100 + sr.rank
            assert (
                len([r for r in rank.resources if r.resource_id == a.resource_id]) == 1
            )
            j = len(rank.resources) - 1
            changes[j] = (kernels / "cut.cubin").read_bytes()
            assert b".text.ncut" in changes[j]
            mod = rank.modules.add(name="nemo-cut", cubin=j)
            f = rank.functions.add()
            f.CopyFrom(fn)
            f.symbol = "ncut"
            f.module = mod.name
            f.parameter_sizes[:] = [8, 8]
            del f.attributes[:]
            g.functions.append(len(rank.functions) - 1)
            from converters.schedule import schedule

            changes[g.resource] = schedule(rank, g, raw, off, ns, syms, rt, encoded)
    assert len(changes) == 4
    return changes
