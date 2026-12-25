
<invoke name="Bash">
<parameter name="command">cd /tmp/tmp4nz2w85h && python -c "import stim,ldpc,pymatching,scipy;print(stim.__version__,ldpc.__version__)"; nproc</parameter>
</invoke>

<invoke name="Write">
<parameter name="file_path">/tmp/tmp4nz2w85h/solution.py</parameter>
<parameter name="content">import numpy as np
import stim
from scipy.sparse import csc_matrix


def solve():
    from ldpc import BpOsdDecoder

    c = stim.Circuit.generated(
        "color_code:memory_xyz",
        distance=5,
        rounds=5,
        after_clifford_depolarization=0.002,
        before_round_data_depolarization=0.002,
        before_measure_flip_probability=0.002,
        after_reset_flip_probability=0.002,
    )
    dem = c.detector_error_model(decompose_errors=False, flatten_loops=True)
    nd = dem.num_detectors
    rows, cols, obs_cols, priors = [], [], [], []
    col = 0
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        dets, flips_obs = set(), False
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets ^= {t.val}
            elif t.is_logical_observable_id() and t.val == 0:
                flips_obs = not flips_obs
        if not dets and not flips_obs:
            continue
        for d in dets:
            rows.append(d)
            cols.append(col)
        obs_cols.append(flips_obs)
        priors.append(p)
        col += 1
    H = csc_matrix(
        (np.ones(len(rows), dtype=np.uint8), (rows, cols)), shape=(nd, col)
    )
    obs = np.array(obs_cols, dtype=np.uint8)

    bp = BpOsdDecoder(
        H,
        error_channel=list(priors),
        max_iter=30,
        bp_method="minimum_sum",
        ms_scaling_factor=0.625,
        osd_method="osd_cs",
        osd_order=6,
    )

    def decoder(dets):
        dets = np.asarray(dets, dtype=np.uint8)
        out = np.zeros(dets.shape[0], dtype=bool)
        uniq, inv = np.unique(dets, axis=0, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        res = np.zeros(len(uniq), dtype=bool)
        for i, s in enumerate(uniq):
            if not s.any():
                continue
            e = bp.decode(s)
            res[i] = bool(int(obs @ e) & 1)
        out[:] = res[inv]
        return out

    return decoder
</parameter>
</invoke>

<invoke name="Bash">
<parameter name="command">cd /tmp/tmp4nz2w85h && cat > /tmp/t.py <<'EOF'
import time,stim,numpy as np,sys
sys.path.insert(0,'/tmp/tmp4nz2w85h')
from solution import solve
t=time.time();d=solve();print("solve",time.time()-t)
c=stim.Circuit.generated("color_code:memory_xyz",distance=5,rounds=5,after_clifford_depolarization=0.002,before_round_data_depolarization=0.002,before_measure_flip_probability=0.002,after_reset_flip_probability=0.002)
det,obs=c.compile_detector_sampler(seed=7).sample(40000,separate_observables=True)
t=time.time();p=d(det);print("dec",time.time()-t,"ler",np.mean(p!=obs[:,0]))
EOF
python /tmp/t.py</parameter>
</invoke>

<invoke name="Bash">
<parameter name="command">cd /tmp/tmp4nz2w85h && python -c "import ldpc;print(ldpc.__version__)"; python /tmp/t.py</parameter>
</invoke>

<invoke name="Bash">
<parameter name="command">cd /tmp/tmp4nz2w85h && python /tmp/t.py</parameter>
</invoke>

<invoke name="Bash">
<parameter name="command">cd /tmp/tmp4nz2w85h && python /tmp/t.py; echo rc=$?</parameter>
</invoke>

<invoke name="Bash">
<parameter name="command">cd /tmp/tmp4nz2w85h && python /tmp/t.py > /tmp/out.txt 2>&1; echo rc=$?; cat /tmp/out.txt</parameter>
</invoke>

<invoke name="Bash">
<parameter name="command">echo hello; ls /tmp/tmp4nz2w85h; which python</parameter>
</invoke>


<invoke name="Bash">
<parameter name="command">ls -la /tmp/tmp4nz2w85h /tmp/t.py; python3 --version 2>&1</parameter>
</invoke>

<invoke name="Bash">
<parameter name="command">cat /tmp/out.txt; uname -a</parameter>
</invoke>

<invoke name="Bash">
<parameter name="command">true</parameter>
</invoke>