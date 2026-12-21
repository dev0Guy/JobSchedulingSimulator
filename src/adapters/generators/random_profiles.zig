//! Random profiles: machines with given capacities (cycled), jobs with a
//! uniform random duration and per-resource demand.
//!   * constant: one demand value per resource for the whole duration
//!   * varying : demand changes at 1–3 random points in time
//! With short_prob > 0, each job is "short" with that probability and then
//! draws its duration from short_min..short_max instead.
//! With modes non-empty, each demand value is drawn from a mixture instead of
//! uniformly: pick a mode uniformly, add Normal(0, sd), round, clamp to
//! demand_min..demand_max.
//! With dur_mean > 0, a (non-short) duration is round(Normal(dur_mean,
//! dur_sd)) clamped to dur_min..dur_max instead of uniform.
const std = @import("std");
const grid = @import("../../grid.zig");
const model = @import("../../model.zig");
const Error = @import("../../ports.zig").usage_generator.Error;
const Elem = grid.Elem;
const Usage = grid.Usage;

pub const RandomProfiles = struct {
    n_machines: usize = 4,
    /// Capacity per machine, cycled: machine i gets caps[i % caps.len]
    /// on every resource.
    caps: []const Elem = &.{ 100, 80, 60, 40 },
    dur_min: u16 = 1,
    dur_max: u16 = 20,
    demand_min: Elem = 0,
    demand_max: Elem = 30,
    varying: bool = false,
    short_min: u16 = 1,
    short_max: u16 = 1,
    /// 0 = off (no extra random draw, so the stream matches older runs).
    short_prob: f64 = 0,
    /// Demand mixture modes; empty = uniform demand (the old stream).
    modes: []const Elem = &.{},
    sd: f64 = 10,
    /// Normal duration mean; 0 = uniform duration (the old stream).
    dur_mean: f64 = 0,
    dur_sd: f64 = 3,
    prng: std.Random.DefaultPrng = .init(0),

    fn demand(self: *RandomProfiles, r: std.Random) Elem {
        if (self.modes.len == 0) return r.intRangeAtMost(Elem, self.demand_min, self.demand_max);
        const m: f64 = @floatFromInt(self.modes[r.uintLessThan(usize, self.modes.len)]);
        const v = @round(m + self.sd * r.floatNorm(f64));
        const lo: f64 = @floatFromInt(self.demand_min);
        const hi: f64 = @floatFromInt(self.demand_max);
        return @intFromFloat(std.math.clamp(v, lo, hi));
    }

    pub fn reset(self: *RandomProfiles, seed: u64) void {
        self.prng = .init(seed +% 1);
    }

    pub fn machineCount(self: *RandomProfiles) usize {
        return self.n_machines;
    }

    pub fn machine(self: *RandomProfiles, index: usize, cap: []Elem) Error!void {
        if (self.caps.len == 0) return error.InvalidInput;
        @memset(cap, self.caps[index % self.caps.len]);
    }

    pub fn job(self: *RandomProfiles, meta: model.JobMeta, out: Usage) Error!u16 {
        _ = meta;
        const r = self.prng.random();
        const short = self.short_prob > 0 and r.float(f64) < self.short_prob;
        const hi: u16 = @intCast(@min(if (short) self.short_max else self.dur_max, out.layout.n_ticks));
        const lo = @min(if (short) self.short_min else self.dur_min, hi);
        const dur = if (!short and self.dur_mean > 0) blk: {
            const v = @round(self.dur_mean + self.dur_sd * r.floatNorm(f64));
            break :blk @as(u16, @intFromFloat(std.math.clamp(v, @as(f64, @floatFromInt(lo)), @as(f64, @floatFromInt(hi)))));
        } else r.intRangeAtMost(u16, lo, hi);
        for (0..out.layout.n_res) |res| {
            const line = out.resourceMut(res)[0..dur];
            if (!self.varying) {
                @memset(line, self.demand(r));
                continue;
            }
            var t: usize = 0;
            while (t < dur) {
                const seg = r.intRangeAtMost(usize, 1, @max(1, dur / 2));
                const end = @min(dur, t + seg);
                @memset(line[t..end], self.demand(r));
                t = end;
            }
        }
        return dur;
    }
};

test "random: short_prob mixes short and normal durations; 0 keeps the old stream" {
    const a = std.testing.allocator;
    const layout = try grid.Layout.init(2, 20, grid.simd.padding);
    const buf = try a.alignedAlloc(Elem, grid.simd.ALIGN, layout.block);
    defer a.free(buf);
    const u = Usage.fromSlice(buf, layout);
    const meta = model.JobMeta{ .id = 0, .arrival = 0 };

    var mix = RandomProfiles{ .dur_min = 5, .dur_max = 5, .short_min = 1, .short_max = 3, .short_prob = 0.5 };
    mix.reset(7);
    var n_short: usize = 0;
    for (0..1000) |_| {
        @memset(buf, 0);
        const d = try mix.job(meta, u);
        try std.testing.expect(d == 5 or (d >= 1 and d <= 3));
        n_short += @intFromBool(d < 5);
    }
    try std.testing.expect(n_short > 400 and n_short < 600);

    // short_prob = 0 draws exactly what the generator drew before the option existed
    var off = RandomProfiles{ .short_min = 1, .short_max = 1 };
    off.reset(3);
    var ref = std.Random.DefaultPrng.init(3 +% 1);
    for (0..50) |_| {
        @memset(buf, 0);
        const d = try off.job(meta, u);
        const r = ref.random();
        try std.testing.expectEqual(r.intRangeAtMost(u16, 1, 20), d);
        for (0..2) |_| _ = r.intRangeAtMost(Elem, 0, 30);
    }
}

test "random: modes give a bimodal demand, clamped to the demand range" {
    const a = std.testing.allocator;
    const layout = try grid.Layout.init(2, 20, grid.simd.padding);
    const buf = try a.alignedAlloc(Elem, grid.simd.ALIGN, layout.block);
    defer a.free(buf);
    const u = Usage.fromSlice(buf, layout);
    const meta = model.JobMeta{ .id = 0, .arrival = 0 };
    var g = RandomProfiles{ .dur_min = 3, .dur_max = 3, .demand_min = 1, .demand_max = 100, .modes = &.{ 30, 70 }, .sd = 10 };
    g.reset(11);
    var low: usize = 0;
    var mid: usize = 0;
    var high: usize = 0;
    for (0..2000) |_| {
        @memset(buf, 0);
        const d = try g.job(meta, u);
        for (0..2) |res| {
            const line = u.resource(res)[0..d];
            for (line) |v| try std.testing.expectEqual(line[0], v); // constant over time
            const v = line[0];
            try std.testing.expect(v >= 1 and v <= 100);
            if (v >= 20 and v <= 40) low += 1 else if (v >= 60 and v <= 80) high += 1 else if (v >= 45 and v <= 55) mid += 1;
        }
    }
    // two peaks with few values between them
    try std.testing.expect(low > 1000 and high > 1000 and mid < 300);
}

test "random: dur_mean gives normal durations, clamped to the dur range" {
    const a = std.testing.allocator;
    const layout = try grid.Layout.init(2, 20, grid.simd.padding);
    const buf = try a.alignedAlloc(Elem, grid.simd.ALIGN, layout.block);
    defer a.free(buf);
    const u = Usage.fromSlice(buf, layout);
    const meta = model.JobMeta{ .id = 0, .arrival = 0 };
    var g = RandomProfiles{ .dur_min = 1, .dur_max = 15, .dur_mean = 7, .dur_sd = 3 };
    g.reset(5);
    var sum: usize = 0;
    var near: usize = 0;
    for (0..4000) |_| {
        @memset(buf, 0);
        const d = try g.job(meta, u);
        try std.testing.expect(d >= 1 and d <= 15);
        sum += d;
        near += @intFromBool(d >= 4 and d <= 10); // within 1 sd: ~68% (+ rounding)
    }
    const mean = @as(f64, @floatFromInt(sum)) / 4000.0;
    try std.testing.expect(mean > 6.8 and mean < 7.2);
    try std.testing.expect(near > 2700 and near < 3300);
}
