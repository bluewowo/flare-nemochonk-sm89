"""Attach the four prefill functions, then apply the validated graph transform."""

import copy
from verify_graphs import records
from verify_prefill import rewrite


def build(source, rank, kernels):
    target = copy.deepcopy(rank)
    changes = {}
    mapping = [
        ("Sm89PrefillFc1Kernel", "nemoWide", "wide"),
        ("Sm89PrefillFc2Kernel", "nemoSecond", "second"),
        ("_merge_owned_topk_kernel", "rankmerge", "select2"),
        ("SelectedPositionPagedForwardKernel", "nemoTail", "attcut"),
    ]
    g = next(g for g in rank.graphs if g.name == "prefill8192")
    nodes = list(records(source.resource(rank, g.resource), g))[: g.node_count]
    for pattern, module, file in mapping:
        indices = {
            n.kernel.function
            for n in nodes
            if n.HasField("kernel")
            and pattern in rank.functions[n.kernel.function].symbol
        }
        assert len(indices) == 1, (module, indices)
        original = rank.functions[indices.pop()]
        fn = target.functions.add()
        fn.CopyFrom(original)
        fn.module = module
        if module == "rankmerge":
            fn.symbol = "merge2"
        payload = (kernels / (file + ".cubin")).read_bytes()
        assert payload.startswith(b"\x7fELF") and fn.symbol.encode() in payload, module
        i = len(rank.resources)
        res = rank.resources.add()
        res.CopyFrom(rank.resources[0])
        res.resource_id = 50000 + rank.rank * 1000 + i
        rank.modules.add(name=module, cubin=i)
        changes[i] = payload
    changes.update(rewrite(source, rank, target))
    rank.functions.extend(target.functions[len(rank.functions) :])
    return changes
