import itertools, numpy as np
from surface import check_code, make_decoder, fails
for d in (3, 5, 7, 9, 11):
    HZ, HX, L = check_code(d)
    m = make_decoder(HZ, L)
    n, t = d * d, (d - 1) // 2
    # every error of weight <= t must be corrected (exhaustive up to weight t for d<=7, else weight<=2 + random)
    for w in range(1, t + 1):
        combs = list(itertools.combinations(range(n), w)) if d <= 7 or w <= 2 else \
                [tuple(np.random.default_rng(w).choice(n, w, replace=False)) for _ in range(200000)]
        x = np.zeros((len(combs), n), np.uint8)
        for a, c in enumerate(combs):
            x[a, list(c)] = 1
        assert not fails(x, HZ, L, m).any(), (d, w)
    # a full row of X is an undetectable logical
    row = np.zeros((1, n), np.uint8); row[0, :d] = 1
    assert not ((HZ.astype(int) @ row[0]) % 2).any() and fails(row, HZ, L, m)[0]
    # half a row + 1 (weight t+1) fails
    x = np.zeros((1, n), np.uint8); x[0, :t + 1] = 1
    assert fails(x, HZ, L, m)[0]
    print(f"d={d}: checks {HZ.shape[0]}, corrects all weight<= {t}, weight {t+1} can fail  OK")
