//! Shared helper for the makespan policies `knapsack` and `knapsack_search`: a
//! compact copy of the waiting jobs and machines, a knapsack that fills one
//! machine, and a whole schedule built from it.
//!
//! Every job is treated as constant at its peak demand, and a machine's free
//! capacity at tick k as the least it will have from k on. Both are exact for
//! constant demand and never promise capacity that is not there otherwise.
const std = @import("std");
const model = @import("../../model.zig");
const Elem = @import("../../grid.zig").Elem;

pub const Alloc = std.mem.Allocator;

pub const Problem = struct {
    n_r: usize,
    n_m: usize,
    /// Longest horizon a running job can still occupy.
    horizon: usize,
    slot: []u32,
    dur: []u32,
    dem: []u32, // [job * n_r + r]
    cap: []u32, // [machine * n_r + r]
    free: []u32, // [machine * n_r + r]: free now and for good
    release: []u32, // [(tick * n_m + machine) * n_r + r]: freed at the start of tick (0 unused)
    max_dur: u32 = 1, // longest waiting job

    pub fn jobs(self: Problem) usize {
        return self.dur.len;
    }
    pub fn demand(self: Problem, j: usize) []const u32 {
        return self.dem[j * self.n_r ..][0..self.n_r];
    }
    pub fn fits(self: Problem, free: []const u32, j: usize) bool {
        for (free, self.demand(j)) |f, d| if (d > f) return false;
        return true;
    }

    /// Copy the waiting jobs (slot order) and machines. Freed with the arena.
    pub fn fromState(a: Alloc, st: *const model.State) !Problem {
        const ms = st.machines;
        const js = st.jobs;
        const n_r = ms.layout.n_res;
        const h = ms.layout.n_ticks;
        var p = Problem{
            .n_r = n_r,
            .n_m = ms.n,
            .horizon = h,
            .slot = try a.alloc(u32, js.count),
            .dur = try a.alloc(u32, js.count),
            .dem = try a.alloc(u32, js.count * n_r),
            .cap = try a.alloc(u32, ms.n * n_r),
            .free = try a.alloc(u32, ms.n * n_r),
            .release = try a.alloc(u32, (h + 1) * ms.n * n_r),
        };
        var i: usize = 0;
        for (0..js.cap) |s| {
            if (!js.isValid(s)) continue;
            p.slot[i] = @intCast(s);
            p.dur[i] = js.duration[s];
            p.max_dur = @max(p.max_dur, p.dur[i]);
            for (js.peakOf(s), 0..) |d, r| p.dem[i * n_r + r] = d;
            i += 1;
        }
        std.debug.assert(i == js.count);
        for (0..ms.n) |m| for (0..n_r) |r| {
            const mach = ms.get(m);
            const row = mach.resource(r);
            p.cap[m * n_r + r] = mach.cap[r];
            var later: u32 = mach.cap[r]; // everything running has ended by tick h
            var k = h;
            while (k > 0) : (k -= 1) {
                const now = @min(later, row[k - 1]);
                p.release[(k * ms.n + m) * n_r + r] = later - now;
                later = now;
            }
            p.free[m * n_r + r] = later;
        };
        return p;
    }

    /// No schedule can end before this tick (counted from now): total work
    /// over total capacity per resource, and the longest job.
    pub fn lowerBound(self: Problem) u64 {
        var lb: u64 = self.max_dur;
        for (0..self.n_r) |r| {
            var work: u64 = 0;
            for (self.dur, 0..) |d, j| work += @as(u64, d) * self.dem[j * self.n_r + r];
            var cap: u64 = 0;
            for (0..self.n_m) |m| cap += self.cap[m * self.n_r + r];
            if (cap > 0) lb = @max(lb, std.math.divCeil(u64, work, cap) catch unreachable);
        }
        return lb;
    }
};

pub const Options = struct {
    length: f32,
    balance: f32,
    /// Factor on each job's value (null = 1): lets a search vary the choice.
    factor: ?[]const f32 = null,
};

/// Fills one machine: among all sets of waiting jobs that fit together now,
/// the one with the highest total value (0/1 knapsack, dynamic programming
/// over the two most loaded resources; further resources are checked along
/// the way, so with three or more the set is good but not proven best).
///
///     value(j) = Σ_r w[r] · d[j][r] / cap[r] · (1 + length · dur / longest waiting)
///     w[r]     = (waiting work on r / mean over resources) ^ balance
pub const Filler = struct {
    const units = 128; // capacities are divided into at most this many steps

    /// Append the chosen jobs to `out`. `gone[j]` jobs are ignored.
    pub fn fill(a: Alloc, p: Problem, m: usize, free: []const u32, gone: []const bool, opt: Options, out: *std.ArrayList(u32)) !void {
        const n_r = p.n_r;
        const cap = p.cap[m * n_r ..][0..n_r];
        const w = try a.alloc(f32, n_r);
        var mean: f32 = 0;
        for (w, 0..) |*x, r| {
            var work: f64 = 0;
            for (p.dur, 0..) |d, j| if (!gone[j]) {
                work += @floatFromInt(@as(u64, d) * p.dem[j * n_r + r]);
            };
            x.* = if (cap[r] > 0) @floatCast(work / @as(f64, @floatFromInt(cap[r]))) else 0;
            mean += x.* / @as(f32, @floatFromInt(n_r));
        }
        // the two most loaded resources span the table
        var d0: usize = 0;
        for (1..n_r) |r| if (w[r] > w[d0]) {
            d0 = r;
        };
        var d1: ?usize = null;
        for (0..n_r) |r| if (r != d0 and (d1 == null or w[r] > w[d1.?])) {
            d1 = r;
        };
        for (w) |*x| x.* = if (mean > 0) std.math.pow(f32, x.* / mean, opt.balance) else 1;

        var longest: u32 = 1;
        for (p.dur, 0..) |d, j| if (!gone[j]) {
            longest = @max(longest, d);
        };
        const s0 = step(cap[d0]);
        const s1 = if (d1) |r| step(cap[r]) else 1;
        const n0 = free[d0] / s0 + 1;
        const n1 = if (d1) |r| free[r] / s1 + 1 else 1;
        const cells = n0 * n1;

        var cand: std.ArrayList(u32) = .empty;
        for (0..p.jobs()) |j| if (!gone[j] and p.fits(free, j)) try cand.append(a, @intCast(j));
        if (cand.items.len == 0) return;

        const words = (cells + 63) / 64;
        const keep = try a.alloc(u64, cand.items.len * words); // keep[c][cell]: job c is in the best set of the cell
        @memset(keep, 0);
        const best = try a.alloc(f32, cells);
        @memset(best, -1);
        best[0] = 0;
        const extra = n_r > 2;
        const used = try a.alloc(u32, if (extra) cells * n_r else 0); // real demand of the cell's set
        @memset(used, 0);

        for (cand.items, 0..) |j, c| {
            const d = p.demand(j);
            const a0 = std.math.divCeil(usize, d[d0], s0) catch unreachable;
            const a1 = if (d1) |r| std.math.divCeil(usize, d[r], s1) catch unreachable else 0;
            if (a0 >= n0 or a1 >= n1) continue; // only after rounding up
            var v: f32 = 0;
            for (d, w, cap) |x, wr, cr| if (cr > 0) {
                v += wr * @as(f32, @floatFromInt(x)) / @as(f32, @floatFromInt(cr));
            };
            v = (v + 1e-6) * (1 + opt.length * @as(f32, @floatFromInt(p.dur[j])) / @as(f32, @floatFromInt(longest)));
            if (opt.factor) |f| v *= f[j];
            const row = keep[c * words ..][0..words];
            var x = n0;
            while (x > a0) {
                x -= 1;
                const to = best[x * n1 ..][0..n1];
                const from = best[(x - a0) * n1 ..][0..n1];
                var y = n1;
                while (y > a1) {
                    y -= 1;
                    const f = from[y - a1];
                    if (f < 0 or f + v <= to[y]) continue;
                    const cell = x * n1 + y;
                    if (extra) {
                        const uf = used[((x - a0) * n1 + y - a1) * n_r ..][0..n_r];
                        const ok = for (uf, d, free) |u, q, fr| {
                            if (u + q > fr) break false;
                        } else true;
                        if (!ok) continue;
                        const ut = used[cell * n_r ..][0..n_r];
                        for (ut, uf, d) |*t, u, q| t.* = u + q;
                    }
                    to[y] = f + v;
                    row[cell / 64] |= @as(u64, 1) << @intCast(cell % 64);
                }
            }
        }
        var cell: usize = 0;
        for (best, 0..) |b, i| if (b > best[cell]) {
            cell = i;
        };
        var c = cand.items.len;
        while (c > 0) {
            c -= 1;
            if (keep[c * words + cell / 64] >> @intCast(cell % 64) & 1 == 0) continue;
            const j = cand.items[c];
            const d = p.demand(j);
            try out.append(a, j);
            cell -= (std.math.divCeil(usize, d[d0], s0) catch unreachable) * n1;
            if (d1) |r| cell -= std.math.divCeil(usize, d[r], s1) catch unreachable;
        }
    }

    fn step(cap: u32) usize {
        return @max(1, std.math.divCeil(usize, cap, units) catch unreachable);
    }
};

/// A complete schedule: start tick (from now) and machine of every job.
pub const Schedule = struct {
    start: []u32,
    machine: []u32,
    end: u32 = 0,

    pub fn init(a: Alloc, n: usize) !Schedule {
        return .{ .start = try a.alloc(u32, n), .machine = try a.alloc(u32, n) };
    }
};

/// Machines over time while a schedule is built.
pub const Clock = struct {
    p: Problem,
    free: []u32,
    rel: []u32, // ring of releases, period horizon + 1
    t: usize = 0,

    pub fn init(a: Alloc, p: Problem) !Clock {
        return .{ .p = p, .free = try a.alloc(u32, p.free.len), .rel = try a.alloc(u32, p.release.len) };
    }
    pub fn restart(self: *Clock) void {
        @memcpy(self.free, self.p.free);
        @memcpy(self.rel, self.p.release);
        @memset(self.rel[0..self.p.free.len], 0);
        self.t = 0;
    }
    pub fn of(self: *const Clock, m: usize) []u32 {
        return self.free[m * self.p.n_r ..][0..self.p.n_r];
    }
    fn at(self: *const Clock, t: usize) []u32 {
        const n = self.p.free.len;
        return self.rel[(t % (self.p.horizon + 1)) * n ..][0..n];
    }
    pub fn place(self: *Clock, s: *Schedule, j: usize, m: usize) void {
        const end = self.t + self.p.dur[j];
        const back = self.at(end)[m * self.p.n_r ..][0..self.p.n_r];
        for (self.of(m), back, self.p.demand(j)) |*f, *b, d| {
            f.* -= d;
            b.* += d;
        }
        s.start[j] = @intCast(self.t);
        s.machine[j] = @intCast(m);
        s.end = @max(s.end, @as(u32, @intCast(end)));
    }
    pub fn advance(self: *Clock) void {
        self.t += 1;
        const back = self.at(self.t);
        for (self.free, back) |*f, *b| {
            f.* += b.*;
            b.* = 0;
        }
    }
};

/// The schedule the `knapsack` policy would produce.
pub fn knapsackSchedule(scratch: *std.heap.ArenaAllocator, p: Problem, opt: Options, clock: *Clock, gone: []bool, s: *Schedule) !void {
    clock.restart();
    s.end = 0;
    @memset(gone, false);
    var left = p.jobs();
    while (left > 0) : (clock.advance()) {
        for (0..p.n_m) |m| {
            _ = scratch.reset(.retain_capacity);
            var picks: std.ArrayList(u32) = .empty;
            try Filler.fill(scratch.allocator(), p, m, clock.of(m), gone, opt, &picks);
            for (picks.items) |j| {
                gone[j] = true;
                left -= 1;
                clock.place(s, j, m);
            }
        }
        // rounding can hide a job that fits; an idle machine must still take it
        for (0..p.jobs()) |j| if (!gone[j]) for (0..p.n_m) |m| if (p.fits(clock.of(m), j)) {
            gone[j] = true;
            left -= 1;
            clock.place(s, j, m);
            break;
        };
    }
}
