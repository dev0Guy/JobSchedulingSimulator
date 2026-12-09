//! Poisson arrivals: `total` jobs, exponential inter-arrival gaps with mean
//! 1/rate ticks (rate = expected jobs per tick). Several jobs can arrive in
//! the same tick. rate = 0 → all jobs at tick 0 (batch).
//! total_min > 0: each reset draws `total` uniformly in total_min..total_max
//! from its own stream (the arrival stream is unchanged).
const std = @import("std");
const model = @import("../../model.zig");
const Error = @import("../../ports.zig").arrival_source.Error;

pub const Poisson = struct {
    total: usize,
    rate: f64,
    prng: std.Random.DefaultPrng = .init(0),
    generated: usize = 0,
    t: f64 = 0, // continuous arrival clock
    /// Random job count per episode; 0 = off (total stays fixed).
    total_min: usize = 0,
    total_max: usize = 0,

    pub fn reset(self: *Poisson, seed: u64) void {
        if (self.total_min > 0) {
            var count = std.Random.DefaultPrng.init(seed ^ 0x9E3779B97F4A7C15);
            self.total = count.random().intRangeAtMost(usize, self.total_min, self.total_max);
        }
        self.prng = .init(seed);
        self.generated = 0;
        self.t = 0;
    }

    pub fn next(self: *Poisson, now: i64) Error!?model.JobMeta {
        if (self.generated >= self.total) return null;
        const at: i64 = @intFromFloat(@floor(self.t));
        if (at > now) return null;
        const meta = model.JobMeta{ .id = @intCast(self.generated), .arrival = at };
        self.generated += 1;
        if (self.rate > 0) self.t += self.prng.random().floatExp(f64) / self.rate;
        return meta;
    }

    pub fn done(self: *Poisson) bool {
        return self.generated >= self.total;
    }
};

test "poisson: count, order, determinism" {
    var p = Poisson{ .total = 50, .rate = 0.7 };
    p.reset(3);
    var last: i64 = 0;
    var n: usize = 0;
    var now: i64 = 0;
    while (!p.done()) : (now += 1) {
        while (try p.next(now)) |m| {
            try std.testing.expect(m.arrival <= now and m.arrival >= last);
            last = m.arrival;
            n += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 50), n);
    const end1 = last;
    p.reset(3);
    now = 0;
    while (!p.done()) : (now += 1) while (try p.next(now)) |m| {
        last = m.arrival;
    };
    try std.testing.expectEqual(end1, last);
}

test "poisson: total_min draws a seeded job count in range, and keeps the arrival stream" {
    var p = Poisson{ .total = 0, .rate = 0, .total_min = 20, .total_max = 100 };
    var seen_lo = false;
    var seen_hi = false;
    for (0..200) |seed| {
        p.reset(seed);
        try std.testing.expect(p.total >= 20 and p.total <= 100);
        seen_lo = seen_lo or p.total < 40;
        seen_hi = seen_hi or p.total > 80;
        const n = p.total;
        p.reset(seed);
        try std.testing.expectEqual(n, p.total);
    }
    try std.testing.expect(seen_lo and seen_hi);
    // same seed, fixed vs random count: same arrival times for the common jobs
    var a = Poisson{ .total = 100, .rate = 0.5 };
    var b = Poisson{ .total = 0, .rate = 0.5, .total_min = 10, .total_max = 100 };
    a.reset(9);
    b.reset(9);
    var now: i64 = 0;
    var got: usize = 0;
    while (!b.done()) : (now += 1) while (try b.next(now)) |mb| {
        const ma = while (true) {
            if (try a.next(now)) |m| break m;
            unreachable;
        };
        try std.testing.expectEqual(ma.arrival, mb.arrival);
        got += 1;
    };
    try std.testing.expectEqual(b.total, got);
}
