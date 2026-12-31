"""Rebuild one signed local TP2 stage. Only use a trusted, self-exported core."""

import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import struct
from ignition.signing import load_key
from verify_graphs import Core, c, replay
from converters import decode, prefill

z = ct.CDLL("libzstd.so.1")
z.ZSTD_compressBound.restype = ct.c_size_t
z.ZSTD_compress.restype = ct.c_size_t


def digest(x):
    return hashlib.sha256(x).digest()


def pack(i):
    return struct.pack("<I", i)


def compress(b):
    tmp = ct.create_string_buffer(z.ZSTD_compressBound(len(b)))
    n = z.ZSTD_compress(tmp, len(tmp), b, len(b), 5)
    assert 0 < n <= len(tmp)
    return tmp.raw[:n]


def write(p, head, offset, body):
    header = json.dumps(head, separators=(",", ":")).encode()
    assert len(header) <= offset - 8
    with p.open("xb") as fp:
        fp.write(struct.pack("<Q", offset - 8))
        fp.write(header.ljust(offset - 8))
        fp.write(body)
    p.chmod(0o444)


def build(orig, dest, key, kernels, name):
    if not __debug__:
        raise RuntimeError("Disable Python optimization to retain layout and signature checks")
    orig = orig.resolve()
    dest = dest.resolve()
    assert orig != dest and orig not in dest.parents and not dest.exists()
    source = Core(orig)
    m = source.manifest
    assert len(m.deployments) == 1 and len(m.ranks) == 2
    f = orig / "model.safetensors"
    with f.open("rb") as stream:
        h = json.loads(stream.read(int.from_bytes(stream.read(8), "little")))
        pos = stream.tell()

    def data(key):
        return source.read(f, key)

    def msg(kind, rank, body):
        fields = [
            b"flare-package-signature-v5",
            pack(2),
            m.core_id,
            m.signer,
            pack(kind),
            pack(0),
            pack(rank),
            body,
        ]
        return b"".join(struct.pack("<Q", len(x)) + x for x in fields)

    pub = key.public_key()
    assert digest(pub.public_bytes_raw()) == m.signer
    pub.verify(m.core_signature, msg(1, 0, m.core_body))
    deploy = m.deployments[0]
    pub.verify(deploy.signature, msg(2, 0, deploy.body))
    dep = c.DeploymentBody.FromString(deploy.body)
    core = c.CoreBody.FromString(m.core_body)
    assert digest(deploy.body) == core.deployments[0].body_digest
    for sr in m.ranks:
        pub.verify(sr.signature, msg(3, sr.rank, sr.body))
        assert dep.ranks[sr.rank].body_digest == digest(sr.body)
    dest.mkdir(mode=0o700)
    locations = c.LocationSet.FromString(data("flare.locations"))
    for l in locations.locations:
        if not l.file:
            continue
        path = dest / l.file
        assert (
            orig.resolve() in (orig / l.file).resolve().parents
            and dest.resolve() in path.resolve().parents
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        if not l.file.endswith(("kernels.safetensors", "graphs.safetensors")):
            os.link(orig / l.file, path)
    for rank in source.ranks:
        if name == "C":
            changes = decode.build(
                source, rank, locations, dest, write, digest, kernels
            )
        elif name == "FADR2":
            changes = prefill.build(source, rank, kernels)
        elif name in ("scratch", "LA15"):
            from converters.la15 import build as optimize
            changes = optimize(source, rank, kernels, name)
        elif name == "multiD2":
            expected = hashlib.sha256(
                (kernels / "select2.cubin").read_bytes()
            ).hexdigest()
            changes = replay(source, rank, expected)
        else:
            raise ValueError(name)
        assert len({res.resource_id for res in rank.resources}) == len(rank.resources)

        for old in sorted(set(rank.resources[j].stored.payload_id for j in changes)):
            location = next(k for k in locations.locations if k.payload_id == old)
            path = orig / location.file
            with path.open("rb") as fp:
                header = json.loads(fp.read(int.from_bytes(fp.read(8), "little")))
                index = fp.tell()
                payload = fp.read()
            assert digest(payload) == old
            new = bytearray()
            for i, x in enumerate(rank.resources):
                if x.stored.payload_id != old:
                    continue
                a = x.stored.offset
                block = payload[a : a + x.stored.nbytes]
                assert len(x.chunk_sha256) == 1 and digest(block) == x.chunk_sha256[0]
                if i in changes:
                    block = compress(changes[i])
                    x.decoded_nbytes = len(changes[i])
                    x.chunk_sha256[0] = digest(block)
                x.stored.offset = len(new)
                x.stored.nbytes = len(block)
                new.extend(block)
            hsh = digest(new)
            for x in rank.resources:
                if x.stored.payload_id == old:
                    x.stored.payload_id = hsh
            pd = next(p for p in rank.payloads if p.id == old)
            pd.id = hsh
            pd.nbytes = len(new)
            location.payload_id = hsh
            header[location.tensor].update(shape=[len(new)], data_offsets=[0, len(new)])
            write(dest / location.file, header, index, new)
        for file in ["kernels.safetensors", "graphs.safetensors"]:
            rel = "deployments/ad102-tp2/rank-" + str(rank.rank) + "/" + file
            if not (dest / rel).exists():
                os.link(orig / rel, dest / rel)
        sr = m.ranks[rank.rank]
        sr.body = rank.SerializeToString()
        dep.ranks[rank.rank].body_digest = digest(sr.body)
    deploy.body = dep.SerializeToString()
    core.deployments[0].body_digest = digest(deploy.body)
    m.core_id = digest(m.core_id + deploy.body + name.encode())
    core.core_id = m.core_id
    m.core_body = core.SerializeToString()
    for sr in m.ranks:
        sr.signature = key.sign(msg(3, sr.rank, sr.body))
    deploy.signature = key.sign(msg(2, 0, deploy.body))
    m.core_signature = key.sign(msg(1, 0, m.core_body))
    manifest = m.SerializeToString()
    ls = locations.SerializeToString()
    body = bytearray(f.read_bytes()[pos:])
    pad = h["align.000000"]["data_offsets"][1] - len(manifest)
    if pad <= 0:
        old = h["align.000000"]["data_offsets"][1]
        inc = (1 - pad + 4095) // 4096 * 4096
        body[old:old] = bytes(inc)
        pad += inc
        for v in h.values():
            if "data_offsets" in v and v["data_offsets"][0] >= old:
                v["data_offsets"] = [x + inc for x in v["data_offsets"]]
    assert pad > 0
    body[: len(manifest) + pad] = manifest + bytes(pad)
    h["align.000000"].update(
        shape=[pad], data_offsets=[len(manifest), len(manifest) + pad]
    )
    h["flare.manifest"].update(shape=[len(manifest)], data_offsets=[0, len(manifest)])
    a, b = h["flare.locations"]["data_offsets"]
    end = h["align.000001"]["data_offsets"][1]
    assert end > a + len(ls)
    body[a : a + len(ls)] = ls
    h["flare.locations"].update(shape=[len(ls)], data_offsets=[a, a + len(ls)])
    h["align.000001"].update(shape=[end - a - len(ls)], data_offsets=[a + len(ls), end])
    write(dest / "model.safetensors", h, pos, body)
    output = Core(dest)
    assert output.manifest == m
    pub.verify(m.core_signature, msg(1, 0, m.core_body))
    pub.verify(deploy.signature, msg(2, 0, deploy.body))
    for sr in m.ranks:
        pub.verify(sr.signature, msg(3, sr.rank, sr.body))
    print(name, dest / "model.safetensors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("C", "FADR2", "multiD2", "scratch", "LA15"))
    for path in ["source", "destination", "key", "kernels"]:
        parser.add_argument(path, type=Path)
    a = parser.parse_args()
    build(a.source, a.destination, load_key(a.key), a.kernels, a.stage)
