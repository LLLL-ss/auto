import timeit, numpy as np
rng = np.random.default_rng(0)
for shape in [(360, 640), (720, 1280)]:
    ev = rng.random(shape, dtype=np.float32)
    n = 500
    t = timeit.timeit(lambda: (ev >= .5).astype(np.uint8), number=n) / n * 1e3
    a = (ev >= .5).astype(np.uint8); b = (ev >= .5).astype(np.uint8)
    print(shape, 'per-call ms = %.3f' % t, 'identical =', np.array_equal(a, b))
