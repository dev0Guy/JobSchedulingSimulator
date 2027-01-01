//! Two classic one-job-at-a-time rules for a short makespan.
//!
//!   lpt : longest job that fits now (Longest Processing Time, Graham 1969);
//!         equal durations by Tetris alignment, which also picks the machine.
//!   l2  : the (job, machine) pair whose demand is nearest to the free
//!         capacity, over all resources (Norm-based Greedy for vector bin
//!         packing, Panigrahy et al. 2011):  min Σ_r ((free[r] − d[r]) / cap[r])²
const std = @import("std");
const model = @import("../../model.zig");
const PairCache = @import("pair_cache.zig").PairCache;
const alignment = @import("tetris.zig").alignment;

pub const Lpt = struct {
    pub const name = "lpt";

    cache: PairCache = .{},

    pub fn deinit(self: *Lpt) void {
        self.cache.deinit();
    }
    pub fn decide(self: *Lpt, st: *const model.State) model.Action {
        self.cache.update(st, alignment, {}) catch @panic("lpt: out of memory");
        const j = st.jobs;
        var best: ?usize = null;
        var it = j.iter();
        while (it.next()) |s| {
            const m = self.cache.bestOf(s) orelse continue;
            if (best) |b| {
                if (j.duration[s] < j.duration[b]) continue;
                if (j.duration[s] == j.duration[b]) {
                    const x = self.cache.row(s)[m];
                    const y = self.cache.row(b)[self.cache.bestOf(b).?];
                    if (x < y or (x == y and j.arrival[s] >= j.arrival[b])) continue;
                }
            }
            best = s;
        }
        const s = best orelse return .wait;
        return .{ .place = .{ .slot = @intCast(s), .machine = @intCast(self.cache.bestOf(s).?) } };
    }
};

pub const L2 = struct {
    pub const name = "l2";

    cache: PairCache = .{},

    pub fn deinit(self: *L2) void {
        self.cache.deinit();
    }
    pub fn decide(self: *L2, st: *const model.State) model.Action {
        self.cache.update(st, distance, {}) catch @panic("l2: out of memory");
        return self.cache.pick(st, PairCache.noPen, {});
    }

    fn distance(_: void, st: *const model.State, s: usize, m: usize) f32 {
        const mach = st.machines.get(m);
        const job = st.jobs.get(s);
        var sum: f32 = 0;
        for (0..st.machines.layout.n_res) |r| {
            const c: f32 = @floatFromInt(@max(1, mach.cap[r]));
            const x = (@as(f32, @floatFromInt(mach.freeNow(r))) - @as(f32, @floatFromInt(job.row(r)[0]))) / c;
            sum += x * x;
        }
        return -sum;
    }
};
