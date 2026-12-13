//! Completion-time heuristics stronger than plain sjf on packing workloads.
//!
//!   area_first : among jobs that fit now, the smallest area
//!                Σ_r Σ_t demand[r][t] (= duration × demand for constant
//!                profiles), on the first machine it fits. Smith's rule with
//!                the job's resource footprint as its size. Ties: oldest.
//!   sjf_tetris : shortest job that fits now; ties in duration are broken by
//!                Tetris alignment (most aligned with free capacity), then
//!                oldest. Picks the machine with the best alignment.
const std = @import("std");
const model = @import("../../model.zig");
const rules = @import("../../engine.zig").rules;
const alignment = @import("tetris.zig").alignment;

fn area(st: *const model.State, s: usize) u64 {
    const j = st.jobs;
    const job = j.get(s);
    var a: u64 = 0;
    for (0..j.layout.n_res) |r| for (job.row(r)[0..j.duration[s]]) |d| {
        a += d;
    };
    return a;
}

pub const AreaFirst = struct {
    pub const name = "area_first";

    pub fn decide(self: *AreaFirst, st: *const model.State) model.Action {
        _ = self;
        const j = st.jobs;
        var best: ?usize = null;
        var best_a: u64 = 0;
        var best_m: usize = 0;
        var it = j.iter();
        while (it.next()) |s| {
            const a = area(st, s);
            if (best) |b| {
                if (a > best_a) continue;
                if (a == best_a and j.arrival[s] >= j.arrival[b]) continue;
            }
            const m = rules.firstMachine(st, s) orelse continue;
            best = s;
            best_a = a;
            best_m = m;
        }
        const s = best orelse return .wait;
        return .{ .place = .{ .slot = @intCast(s), .machine = @intCast(best_m) } };
    }
};

pub const SjfTetris = struct {
    pub const name = "sjf_tetris";

    pub fn decide(self: *SjfTetris, st: *const model.State) model.Action {
        _ = self;
        const j = st.jobs;
        var best: ?usize = null;
        var best_m: usize = 0;
        var best_al: f32 = 0;
        var it = j.iter();
        while (it.next()) |s| {
            if (best) |b| if (j.duration[s] > j.duration[b]) continue;
            for (0..st.machines.n) |m| {
                if (!rules.fitsNow(st, s, m)) continue;
                const al = alignment({}, st, s, m);
                if (best) |b| {
                    if (j.duration[s] == j.duration[b]) {
                        if (al < best_al) continue;
                        if (al == best_al and (s == b or j.arrival[s] >= j.arrival[b])) continue;
                    }
                }
                best = s;
                best_m = m;
                best_al = al;
            }
        }
        const s = best orelse return .wait;
        return .{ .place = .{ .slot = @intCast(s), .machine = @intCast(best_m) } };
    }
};
