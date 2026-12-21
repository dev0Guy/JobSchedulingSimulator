//! Gamma renewal arrivals: `total` jobs, inter-arrival gaps ~ Gamma(shape k)
//! with mean 1/rate ticks (scale = 1/(rate·k)). Coefficient of variation of
//! the gaps is 1/√k: k = 1 is Poisson, k < 1 is bursty (clusters + silences),
//! k > 1 is more regular than Poisson.
const std = @import("std");
const model = @import("../../model.zig");
const Error = @import("../../ports.zig").arrival_source.Error;

/// Gamma(shape, 1) draw. Marsaglia–Tsang (2000); shape < 1 via the boost
/// Gamma(k) = Gamma(k+1) · U^(1/k).
pub fn gamma(r: std.Random, shape: f64) f64 {
    if (shape < 1) {
        const u = 1.0 - r.float(f64); // (0, 1]
        return gamma(r, shape + 1) * std.math.pow(f64, u, 1.0 / shape);
    }
    const d = shape - 1.0 / 3.0;
    const c = 1.0 / @sqrt(9.0 * d);
    while (true) {
        const x = r.floatNorm(f64);
        const v0 = 1.0 + c * x;
        if (v0 <= 0) continue;
        const v = v0 * v0 * v0;
        const u = 1.0 - r.float(f64);
        if (@log(u) < 0.5 * x * x + d - d * v + d * @log(v)) return d * v;
    }
}

pub const GammaArrivals = struct {
    total: usize,
    rate: f64,
    shape: f64 = 1,
    prng: std.Random.DefaultPrng = .init(0),
    generated: usize = 0,
    t: f64 = 0,

    pub fn reset(self: *GammaArrivals, seed: u64) void {
        self.prng = .init(seed +% 17);
        self.generated = 0;
        self.t = 0;
    }

    pub fn next(self: *GammaArrivals, now: i64) Error!?model.JobMeta {
        if (self.generated >= self.total) return null;
        if (self.rate <= 0 or self.shape <= 0) return error.InvalidInput;
        const at: i64 = @intFromFloat(@floor(self.t));
        if (at > now) return null;
        const meta = model.JobMeta{ .id = @intCast(self.generated), .arrival = at };
        self.generated += 1;
        self.t += gamma(self.prng.random(), self.shape) / (self.rate * self.shape);
        return meta;
    }

    pub fn done(self: *GammaArrivals) bool {
        return self.generated >= self.total;
    }
};

test "gamma sampler: mean k and variance k" {
    var p = std.Random.DefaultPrng.init(1);
    for ([_]f64{ 0.3, 1, 4 }) |k| {
        var s: f64 = 0;
        var s2: f64 = 0;
        const n = 200_000;
        for (0..n) |_| {
            const g = gamma(p.random(), k);
            try std.testing.expect(g >= 0);
            s += g;
            s2 += g * g;
        }
        const mean = s / n;
        const vari = s2 / n - mean * mean;
        try std.testing.expectApproxEqRel(k, mean, 0.03);
        try std.testing.expectApproxEqRel(k, vari, 0.06);
    }
}

test "gamma arrivals: count, order, mean rate, determinism" {
    var a = GammaArrivals{ .total = 4000, .rate = 0.5, .shape = 0.5 };
    a.reset(7);
    var now: i64 = 0;
    var n: usize = 0;
    var last: i64 = 0;
    while (!a.done()) : (now += 1) while (try a.next(now)) |m| {
        try std.testing.expect(m.arrival >= last and m.arrival <= now);
        last = m.arrival;
        n += 1;
    };
    try std.testing.expectEqual(@as(usize, 4000), n);
    // 4000 jobs at 0.5/tick ≈ 8000 ticks
    try std.testing.expect(last > 7200 and last < 8800);
    const end1 = last;
    a.reset(7);
    now = 0;
    while (!a.done()) : (now += 1) while (try a.next(now)) |m| {
        last = m.arrival;
    };
    try std.testing.expectEqual(end1, last);
}
