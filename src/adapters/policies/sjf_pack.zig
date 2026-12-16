//! Completion-time heuristics stronger than plain sjf on packing workloads.
//!
//!   area_first : among jobs that fit now, the smallest area
//!                Σ_r Σ_t demand[r][t] (= duration × demand for constant
//!                profiles), on the first machine it fits. Smith's rule with
//!                the job's resource footprint as its size. Ties: oldest.
//!   sjf_tetris : shortest job that fits now; ties in duration are broken by
//!                Tetris alignment (most aligned with free capacity), then
//!                oldest. Picks the machine with the best alignment.
//!   sjf_best_fit : the same with best_fit's score (least capacity left now).
const std = @import("std");
const model = @import("../../model.zig");
const rules = @import("../../engine.zig").rules;
const alignment = @import("tetris.zig").alignment;
const BestFit = @import("best_fit.zig").BestFit;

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

pub const SjfTetris = SjfTieBreak("sjf_tetris", alignment);
pub const SjfBestFit = SjfTieBreak("sjf_best_fit", BestFit.score);

/// Shortest job that fits now; equal durations: highest score, then oldest.
fn SjfTieBreak(
    comptime policy_name: []const u8,
    comptime score: fn (void, *const model.State, usize, usize) f32,
) type {
    return struct {
        pub const name = policy_name;

        pub fn decide(_: *@This(), st: *const model.State) model.Action {
            const j = st.jobs;
            var best: ?usize = null;
            var best_m: usize = 0;
            var best_score: f32 = 0;
            var it = j.iter();
            while (it.next()) |s| {
                if (best) |b| if (j.duration[s] > j.duration[b]) continue;
                if (rules.knownBlocked(st, s)) continue;
                var fits_any = false;
                for (0..st.machines.n) |m| {
                    if (!rules.fitsNow(st, s, m)) continue;
                    fits_any = true;
                    const sc = score({}, st, s, m);
                    if (best) |b| if (j.duration[s] == j.duration[b]) {
                        if (sc < best_score) continue;
                        if (sc == best_score and (s == b or j.arrival[s] >= j.arrival[b])) continue;
                    };
                    best = s;
                    best_m = m;
                    best_score = sc;
                }
                if (!fits_any) rules.markBlocked(st, s);
            }
            const s = best orelse return .wait;
            return .{ .place = .{ .slot = @intCast(s), .machine = @intCast(best_m) } };
        }
    };
}
