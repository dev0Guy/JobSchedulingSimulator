//! Adaptive fit: short jobs first, traded against how well a job fills the
//! machine, with length counting more as the queue grows. Over all (job,
//! machine) pairs that fit now, choose the highest
//!
//!     size·ln(Σ_r demand_r) + peak·max_r demand_r − left·Σ_r free_r after
//!       − imbalance·(max_r − min_r of free_r after) + align·Σ_r free_r·demand_r
//!       + age·ln(1 + waited/dur) − (dur + queue·ln(1 + waiting jobs))·ln(dur)
//!
//! demand (the mean over the job's run; the maximum for `peak`) and free
//! capacity are fractions of the machine's capacity. sjf_best_fit uses the
//! space only to break ties between equally short jobs; here a slightly
//! longer job wins if it fits much better, and large jobs start while a good
//! gap exists. The defaults are rounded from weights tuned for staggered
//! arrivals (docs/custom_vs_sjf_best_fit.md). Ties: oldest job.
const std = @import("std");
const model = @import("../../model.zig");
const PairCache = @import("pair_cache.zig").PairCache;

pub const AdaptiveFit = struct {
    pub const name = "adaptive_fit";

    dur: f32 = 0,
    queue: f32 = 0.5,
    size: f32 = 1,
    peak: f32 = 1,
    left: f32 = 2,
    imbalance: f32 = 0,
    @"align": f32 = 0,
    age: f32 = 0,
    cache: PairCache = .{},

    pub fn deinit(self: *AdaptiveFit) void {
        self.cache.deinit();
    }

    fn score(w: *const AdaptiveFit, st: *const model.State, s: usize, m: usize) f32 {
        const mach = st.machines.get(m);
        const job = st.jobs.get(s);
        const dur = st.jobs.duration[s];
        var size: f32 = 0;
        var peak: f32 = 0;
        var left: f32 = 0;
        var al: f32 = 0;
        var hi: f32 = -std.math.inf(f32);
        var lo: f32 = std.math.inf(f32);
        for (0..st.machines.layout.n_res) |r| {
            const cap: f32 = @floatFromInt(@max(1, mach.cap[r]));
            const free: f32 = @floatFromInt(mach.freeNow(r));
            const row = job.row(r)[0..dur];
            var sum: u64 = 0;
            for (row) |d| sum += d;
            const now: f32 = @floatFromInt(row[0]);
            size += @as(f32, @floatFromInt(sum)) / (cap * @as(f32, @floatFromInt(dur)));
            peak = @max(peak, @as(f32, @floatFromInt(std.mem.max(@TypeOf(row[0]), row))) / cap);
            const after = (free - now) / cap;
            left += after;
            al += free * now / (cap * cap);
            hi = @max(hi, after);
            lo = @min(lo, after);
        }
        return w.size * @log(@max(size, 1e-3)) + w.peak * peak - w.left * left -
            w.imbalance * (hi - lo) + w.@"align" * al;
    }

    const Ctx = struct { w: *const AdaptiveFit, len: f32 };

    fn pen(c: Ctx, st: *const model.State, s: usize) f32 {
        const d: f32 = @floatFromInt(st.jobs.duration[s]);
        const waited: f32 = @floatFromInt(@max(0, st.now - st.jobs.arrival[s]));
        return c.len * @log(d) - c.w.age * @log(1 + waited / d);
    }

    pub fn decide(self: *AdaptiveFit, st: *const model.State) model.Action {
        self.cache.update(st, score, @as(*const AdaptiveFit, self)) catch @panic("adaptive_fit: out of memory");
        var n: f32 = 0;
        var it = st.jobs.iter();
        while (it.next()) |_| n += 1;
        return self.cache.pick(st, pen, Ctx{ .w = self, .len = self.dur + self.queue * @log(1 + n) });
    }
};
