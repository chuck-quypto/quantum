import math
import os
import multiprocessing as mp
import numpy as np
import stim
import pymatching

_G = {}


def _circuit():
    return stim.Circuit(str(stim.Circuit.generated(
        "surface_code:rotated_memory_x", distance=5, rounds=5,
        after_clifford_depolarization=0.001,
        before_round_data_depolarization=0.006,
        before_measure_flip_probability=0.002)).replace(
        "DEPOLARIZE1(0.006)", "PAULI_CHANNEL_1(0.00015, 0.006, 0.00015)"))


def _build():
    dem = _circuit().detector_error_model(decompose_errors=True).flattened()
    edge_p = {}
    edge_obs = {}
    hyper = []  # (p, [keys])
    for inst in dem:
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        comps = []
        dets, obs = [], 0
        for t in list(inst.targets_copy()) + [stim.target_separator()]:
            if t.is_separator():
                if dets:
                    key = tuple(sorted(dets)) if len(dets) == 2 else (dets[0], -1)
                    comps.append(key)
                    edge_obs[key] = obs
                dets, obs = [], 0
            elif t.is_relative_detector_id():
                dets.append(t.val)
            elif t.is_logical_observable_id():
                obs ^= 1
        for key in comps:
            q = edge_p.get(key, 0.0)
            edge_p[key] = q * (1 - p) + p * (1 - q)
        if len(comps) > 1:
            hyper.append((p, comps))
    nd = dem.num_detectors
    parent = list(range(nd))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for key in edge_p:
        if key[1] != -1:
            parent[find(key[0])] = find(key[1])
    xroots = {find(k[0]) for k in edge_p if edge_obs[k]}
    isx = np.array([find(i) in xroots for i in range(nd)])
    xdets = np.nonzero(isx)[0]
    zdets = np.nonzero(~isx)[0]
    xmap = {int(d): i for i, d in enumerate(xdets)}
    zmap = {int(d): i for i, d in enumerate(zdets)}
    zinv = {i: d for d, i in zmap.items()}

    def mk(dmap):
        m = pymatching.Matching()
        for key, p in edge_p.items():
            if key[0] not in dmap:
                continue
            w = math.log((1 - p) / p)
            fid = {0} if edge_obs[key] else set()
            a = dmap[key[0]]
            if key[1] == -1:
                m.add_boundary_edge(a, fault_ids=fid, weight=w, error_probability=p)
            else:
                m.add_edge(a, dmap[key[1]], fault_ids=fid, weight=w, error_probability=p)
        m.set_boundary_nodes(set())
        return m

    mx = mk(xmap)
    mz = mk(zmap)
    # partners: Z-graph edge (original ids) -> list of (p_h, X-graph edge in sub ids, original X edge)
    zp = {}
    for p, comps in hyper:
        xs = [k for k in comps if k[0] in xmap]
        zs = [k for k in comps if k[0] in zmap]
        for kz in zs:
            for kx in xs:
                sub = (xmap[kx[0]], -1 if kx[1] == -1 else xmap[kx[1]])
                zp.setdefault(kz, []).append((p, sub, kx))
    _G.update(mx=mx, mz=mz, edge_p=edge_p, edge_obs=edge_obs, zp=zp,
              xdets=xdets, zdets=zdets, zinv=zinv)


def _set(m, key, p, obs):
    w = math.log((1 - p) / p)
    fid = {0} if obs else set()
    if key[1] == -1:
        m.add_boundary_edge(key[0], fault_ids=fid, weight=w, error_probability=p,
                            merge_strategy="replace")
    else:
        m.add_edge(key[0], key[1], fault_ids=fid, weight=w, error_probability=p,
                   merge_strategy="replace")


def _decode_chunk(dets):
    if not _G:
        _build()
    mx, mz = _G["mx"], _G["mz"]
    edge_p, edge_obs, zp, zinv = _G["edge_p"], _G["edge_obs"], _G["zp"], _G["zinv"]
    dx = dets[:, _G["xdets"]]
    dz = dets[:, _G["zdets"]]
    base = mx.decode_batch(dx)[:, 0].astype(bool)
    out = base.copy()
    for i in range(len(dets)):
        sz = dz[i]
        if not sz.any() or not dx[i].any():
            continue
        edges = mz.decode_to_edges_array(sz)
        newp = {}
        for a, b in edges:
            a = zinv[int(a)]
            b = -1 if b == -1 else zinv[int(b)]
            key = (a, b) if b == -1 else ((a, b) if a < b else (b, a))
            pe = edge_p.get(key)
            if pe is None:
                continue
            for ph, sub, kx in zp.get(key, ()):
                c = min(0.5, ph / pe)
                if c > newp.get(sub, (edge_p[kx],))[0]:
                    newp[sub] = (c, kx)
        if not newp:
            continue
        for sub, (p, kx) in newp.items():
            _set(mx, sub, p, edge_obs[kx])
        out[i] = bool(mx.decode(dx[i])[0])
        for sub, (p, kx) in newp.items():
            _set(mx, sub, edge_p[kx], edge_obs[kx])
    return out


def solve():
    _build()

    def decoder(dets):
        dets = np.asarray(dets, dtype=np.uint8)
        n = len(dets)
        nproc = min(4, os.cpu_count() or 1)
        if n < 2000 or nproc == 1:
            return _decode_chunk(dets)
        chunks = np.array_split(dets, nproc * 8)
        try:
            ctx = mp.get_context("fork")
        except ValueError:
            ctx = mp.get_context()
        with ctx.Pool(nproc) as pool:
            res = pool.map(_decode_chunk, chunks)
        return np.concatenate(res)

    return decoder
