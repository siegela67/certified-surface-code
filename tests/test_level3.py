"""Level 3 (length d+6 paths) checks.
(1) LevelPath(ctx, 2) and ResidualPath(ctx, 2) give exactly the same y as the enumeration-verified Level2 / Residual2.
(2) Unbiasedness of the split: E[residual2] = E[level3] + E[residual3], tested statistically at d = 5, 7 with p
    large enough that these regions carry measurable mass."""
import numpy as np
from surface import fails
from multilevel import Context, Level2, Residual2, LevelPath, ResidualPath, run_level

rng = np.random.default_rng(3)
for d in (5, 7, 9):
    ctx = Context(d, 0.05)
    for old, new in ((Level2(ctx), LevelPath(ctx, 2)), (Residual2(ctx), ResidualPath(ctx, 2))):
        x = old.sample(rng, 4000); F = fails(x, ctx.HZ, ctx.L, ctx.mt)
        a, b = old.y(x, F), new.y(x, F)
        assert np.array_equal(a, b), (d, old.name)
    print(f"d={d}: LevelPath(2) and ResidualPath(2) identical to Level2 / Residual2 on 4000 samples each")

for d, p, M in ((5, 0.08, 400_000), (7, 0.06, 200_000)):
    ctx = Context(d, p)
    r2, _ = run_level(ctx, ResidualPath(ctx, 2), rng, M)
    l3, _ = run_level(ctx, LevelPath(ctx, 3), rng, M // 4)
    r3, _ = run_level(ctx, ResidualPath(ctx, 3), rng, M)
    lhs, se_l = r2.mean(), r2.std() / np.sqrt(len(r2))
    rhs, se_r = l3.mean() + r3.mean(), np.hypot(l3.std() / np.sqrt(len(l3)), r3.std() / np.sqrt(len(r3)))
    z = (lhs - rhs) / np.hypot(se_l, se_r)
    print(f"d={d} p={p}: R2 (via B) = {lhs:.4e} ± {se_l:.1e};  level3 + R3 = {l3.mean():.4e} + {r3.mean():.4e} = {rhs:.4e} ± {se_r:.1e};  z = {z:.2f}")
    assert abs(z) < 3.5
print("ok")
