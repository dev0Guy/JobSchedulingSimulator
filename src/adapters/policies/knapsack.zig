//! Knapsack filling: instead of choosing one job at a time, choose the whole
//! set of jobs that fills a machine best. See `plan.Filler` for the value.
//!
//! Idea: bin packing's "fill one bin as full as possible" (Minimum Bin Slack,
//! Gupta & Ho 1999) and the dynamic-programming job selection of Lookahead
//! Optimizing Scheduler (Shmueli & Feitelson), here with several resources.
//! `length` prefers long jobs, so that none is left over at the end;
//! `balance` prefers the resource with the most waiting work.
const std = @import("std");
const model = @import("../../model.zig");
const rules = @import("../../engine.zig").rules;
const plan = @import("plan.zig");

pub const Knapsack = struct {
    pub const name = "knapsack";

    length: f32 = 0.3,
    balance: f32 = 8,
    mem: Mem = .{},

    const Mem = struct {
        arena: ?std.heap.ArenaAllocator = null,
        epoch: u64 = std.math.maxInt(u64),
        machine: usize = 0, // next machine to fill this tick
        picks: []const Pick = &.{},
    };
    const Pick = struct { slot: u32, id: u32 };

    pub fn deinit(self: *Knapsack) void {
        if (self.mem.arena) |*a| a.deinit();
        self.mem = .{};
    }

    pub fn decide(self: *Knapsack, st: *const model.State) model.Action {
        const mem = &self.mem;
        const ms = st.machines;
        if (mem.epoch != ms.epoch) {
            mem.epoch = ms.epoch;
            mem.machine = 0;
            mem.picks = &.{};
        }
        while (true) {
            while (mem.picks.len > 0) {
                const p = mem.picks[0];
                mem.picks = mem.picks[1..];
                if (!st.jobs.isValid(p.slot) or st.jobs.id[p.slot] != p.id) continue;
                if (rules.fitsNow(st, p.slot, mem.machine - 1))
                    return .{ .place = .{ .slot = p.slot, .machine = @intCast(mem.machine - 1) } };
            }
            if (mem.machine == ms.n) break;
            self.fill(st, mem.machine) catch @panic("knapsack: out of memory");
            mem.machine += 1;
        }
        // jobs that fit only exactly (rounding, demand varying over time)
        var it = st.jobs.iter();
        while (it.next()) |s| if (rules.firstMachine(st, s)) |m|
            return .{ .place = .{ .slot = @intCast(s), .machine = @intCast(m) } };
        return .wait;
    }

    fn fill(self: *Knapsack, st: *const model.State, m: usize) !void {
        const mem = &self.mem;
        if (mem.arena == null) mem.arena = .init(std.heap.page_allocator);
        _ = mem.arena.?.reset(.retain_capacity);
        const a = mem.arena.?.allocator();
        const p = try plan.Problem.fromState(a, st);
        const gone = try a.alloc(bool, p.jobs());
        @memset(gone, false);
        var out: std.ArrayList(u32) = .empty;
        try plan.Filler.fill(a, p, m, p.free[m * p.n_r ..][0..p.n_r], gone, .{ .length = self.length, .balance = self.balance }, &out);
        const picks = try a.alloc(Pick, out.items.len);
        for (picks, out.items) |*x, j| x.* = .{ .slot = p.slot[j], .id = st.jobs.id[p.slot[j]] };
        mem.picks = picks;
    }
};
