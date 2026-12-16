//! Random profiles: machines with given capacities (cycled), jobs with a
//! uniform random duration and per-resource demand.
//!   * constant: one demand value per resource for the whole duration
//!   * varying : demand changes at 1–3 random points in time
//! With short_prob > 0, each job is "short" with that probability and then
//! draws its duration from short_min..short_max instead.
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
    prng: std.Random.DefaultPrng = .init(0),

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
        const dur = r.intRangeAtMost(u16, lo, hi);
        for (0..out.layout.n_res) |res| {
            const line = out.resourceMut(res)[0..dur];
            if (!self.varying) {
                @memset(line, r.intRangeAtMost(Elem, self.demand_min, self.demand_max));
                continue;
            }
            var t: usize = 0;
            while (t < dur) {
                const seg = r.intRangeAtMost(usize, 1, @max(1, dur / 2));
                const end = @min(dur, t + seg);
                @memset(line[t..end], r.intRangeAtMost(Elem, self.demand_min, self.demand_max));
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
