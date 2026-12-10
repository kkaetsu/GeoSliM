"""GPU timing with validation outside each synchronized measurement interval."""
import hashlib
import math
import statistics
import time


def measure(call, *, repeats, check, synchronize, timer=time.perf_counter, on_check=lambda evidence: None):
    if repeats < 1:
        raise ValueError('At least one measured repetition is required')
    checks = []
    def invoke(kind, index):
        started = timer()
        output = call()
        synchronize(output)
        seconds = timer()-started
        # No host validation/score/diagnostic reduction is inside the timer.
        evidence = check(output)
        checks.append(dict(kind=kind,index=index,seconds=seconds,**evidence))
        on_check(checks[-1])
        return output,seconds
    output,first = invoke('first_call',0)
    output,_ = invoke('warmup',0)
    times=[]
    for i in range(repeats):
        output,seconds = invoke('warm',i)
        times.append(seconds)
    digests={c['permutation_sha256'] for c in checks}
    if len(digests)!=1:
        raise RuntimeError('Same-input/key repeated calls produced different permutations')
    return output,dict(first_call_s=first,first_call_scope='first call in cell process; may hit an in-process JIT cache',
        warmups=1,repeats=repeats,times_s=times,median_s=statistics.median(times),
        checks=checks,all_calls_validated=True,permutation_bit_equal=True,
        timed_boundary='GPU-resident input to synchronized GPU permutation; host validation excluded')


def validate_permutation(value, n):
    import numpy as np
    array=np.asarray(value)
    if array.shape!=(n,) or array.dtype.kind not in 'iu' or not np.array_equal(np.sort(array),np.arange(n)):
        raise ValueError('A complete integer permutation is required before any cast')
    return array.astype(np.int32,copy=False)


def score(manifold, source, target, permutation):
    import numpy as np
    source=np.asarray(source,dtype=np.float64)
    assigned=np.asarray(target,dtype=np.float64)[permutation]
    if manifold=='sphere':
        edges=np.arccos(np.clip(np.sum(source*assigned,axis=1),-1.,1.))**2
    elif manifold=='torus':
        delta=assigned-source
        edges=np.sum(np.arctan2(np.sin(delta),np.cos(delta))**2,axis=1)
    else:
        raise ValueError('Unknown manifold')
    value=float(np.mean(edges))
    if not math.isfinite(value):
        raise ValueError('Nonfinite original-space cost')
    return value


def permutation_evidence(value, n):
    permutation=validate_permutation(value,n)
    return permutation,dict(permutation_sha256=hashlib.sha256(permutation.tobytes()).hexdigest())
