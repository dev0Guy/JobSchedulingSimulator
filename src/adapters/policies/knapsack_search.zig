//! The best of many `knapsack` schedules.
//!
//! Plans every waiting job at once: builds the `knapsack` schedule, then
//! `restarts` more with randomly varied settings and job values, and follows
//! the shortest (equal lengths: the one with the least work in its last
//! ticks). It stops early at the lower bound. The `knapsack` schedule is one
//! of the candidates, so on a batch the result is never longer than that.
//!
//! The same seed gives the same schedule. It plans again only when a job
//! arrives that the plan does not know, so with arrivals over time it plans
//! for the jobs that are already here; it is meant for batch workloads.
const std = @import("std");
const model = @import("../../model.zig");
const rules = @import("../../engine.zig").rules;
const plan = @import("plan.zig");

pub const KnapsackSearch = struct {
    pub const name = "knapsack_search";

    restarts: u32 = 20,
    length: f32 = 0.3,
    balance: f32 = 8,
    mem: Mem = .{},

    const Mem = struct {
        seed: u64 = 0,
        arena: ?std.heap.ArenaAllocator = null,
        planned_at: i64 = 0,
        p: ?plan.Problem = null,
        ids: []const u32 = &.{},
        best: plan.Schedule = undefined,
        by_start: []const u32 = &.{},
        pos: usize = 0,
    };

    pub fn reset(self: *KnapsackSearch, seed: u64) void {
        self.mem.seed = seed;
        self.mem.p = null;
    }
    pub fn deinit(self: *KnapsackSearch) void {
        if (self.mem.arena) |*a| a.deinit();
        self.mem = .{};
    }

    pub fn decide(self: *KnapsackSearch, st: *const model.State) model.Action {
        if (st.jobs.count == 0) return .wait;
        if (!self.current(st)) self.replan(st) catch @panic("knapsack_search: out of memory");
        const mem = &self.mem;
        const j = mem.by_start[mem.pos];
        if (mem.planned_at + mem.best.start[j] > st.now) return .wait;
        mem.pos += 1;
        return .{ .place = .{ .slot = mem.p.?.slot[j], .machine = mem.best.machine[j] } };
    }

    /// Does the rest of the plan hold exactly the waiting jobs, and can its
    /// next job start when planned?
    fn current(self: *const KnapsackSearch, st: *const model.State) bool {
        const mem = &self.mem;
        const p = mem.p orelse return false;
        const rest = mem.by_start[mem.pos..];
        if (rest.len != st.jobs.count) return false;
        for (rest) |j| {
            const s = p.slot[j];
            if (!st.jobs.isValid(s) or st.jobs.id[s] != mem.ids[j]) return false;
        }
        const at = mem.planned_at + mem.best.start[rest[0]];
        return at > st.now or (at == st.now and rules.fitsNow(st, p.slot[rest[0]], mem.best.machine[rest[0]]));
    }

    fn replan(self: *KnapsackSearch, st: *const model.State) !void {
        const mem = &self.mem;
        if (mem.arena == null) mem.arena = .init(std.heap.page_allocator);
        _ = mem.arena.?.reset(.retain_capacity);
        const a = mem.arena.?.allocator();
        var scratch = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer scratch.deinit();

        const p = try plan.Problem.fromState(a, st);
        const n = p.jobs();
        const gone = try a.alloc(bool, n);
        const factor = try a.alloc(f32, n);
        var clock = try plan.Clock.init(a, p);
        var best = try plan.Schedule.init(a, n);
        var trial = try plan.Schedule.init(a, n);
        try plan.knapsackSchedule(&scratch, p, .{ .length = self.length, .balance = self.balance }, &clock, gone, &best);

        var prng = std.Random.DefaultPrng.init(mem.seed);
        const r = prng.random();
        const bound = p.lowerBound();
        var cost = score(p, best);
        for (0..self.restarts) |_| {
            if (best.end <= bound) break;
            const noise = 0.3 * r.float(f32);
            for (factor) |*x| x.* = 1 + noise * (2 * r.float(f32) - 1);
            const opt = plan.Options{ .length = 1.5 * r.float(f32), .balance = 1 + 9 * r.float(f32), .factor = factor };
            try plan.knapsackSchedule(&scratch, p, opt, &clock, gone, &trial);
            const c = score(p, trial);
            if (c >= cost) continue;
            cost = c;
            std.mem.swap(plan.Schedule, &best, &trial);
        }

        const by_start = try a.alloc(u32, n);
        for (by_start, 0..) |*o, k| o.* = @intCast(k);
        std.sort.pdq(u32, by_start, best, earlier);
        const ids = try a.alloc(u32, n);
        for (ids, p.slot) |*x, s| x.* = st.jobs.id[s];
        mem.planned_at = st.now;
        mem.p = p;
        mem.ids = ids;
        mem.best = best;
        mem.by_start = by_start;
        mem.pos = 0;
    }

    fn earlier(s: plan.Schedule, a: u32, b: u32) bool {
        return if (s.start[a] != s.start[b]) s.start[a] < s.start[b] else a < b;
    }

    /// Makespan, plus less than one tick for the work in the last ticks.
    fn score(p: plan.Problem, s: plan.Schedule) f64 {
        const tail = 6;
        const from = s.end -| tail;
        var w: f64 = 0;
        for (s.start, p.dur, 0..) |st, d, j| {
            var t = @max(st, from);
            while (t < st + d) : (t += 1) for (p.demand(j), 0..) |x, r| {
                const c = p.cap[s.machine[j] * p.n_r + r];
                if (c > 0) w += @as(f64, @floatFromInt(x * (t - from + 1))) / @as(f64, @floatFromInt(c));
            };
        }
        const most: f64 = @floatFromInt(p.n_m * p.n_r * (tail * (tail + 1) / 2));
        return @as(f64, @floatFromInt(s.end)) + w / (most + 1);
    }
};
