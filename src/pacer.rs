//! Frame pacing: the beat grid the presenting thread sleeps on.
//!
//! The runtime paces the presenting thread in `services/vi.rs`. This tool runs the same
//! rule offline against a simulated per-frame cost, so a pacing policy can be compared on
//! this machine without launching a game: how many frames land on the 16.7 ms beat, how
//! many drift into 17-25 ms (the judder the eye reads), how often the thread sleeps, and
//! how much the OS timer overshoots each sleep.

use std::time::{Duration, Instant};

pub const BEAT_NS: u64 = 1_000_000_000 / 60;
pub const SPIN_TAIL_NS: u64 = 1_500_000;
/// Windows lands a sleep late by its timer granularity, about 2 ms with timeBeginPeriod(1).
pub const TIMER_GRANULARITY_NS: u64 = 2_000_000;

/// What the pacer does with one frame that has just arrived.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Policy {
    /// Sleep when the next scheduled beat is still in the future; when a frame lands after
    /// its beat, sleep nothing and re-phase. Shipped, and the best measured on a CPU-bound
    /// menu (~60 fps, 3 hitches over 100 ms in 3630 frames).
    SleepAhead,
    /// Sleep to the next beat after the frame arrives, so spacing is never under one beat.
    /// Enforces 60 fps on a fast game, and measured 40-47 fps on a CPU-bound menu: sleeping
    /// to every beat adds latency the frame then spends on work, pushing cadence to 2 beats.
    BeatFloor,
    /// Never sleep: the game runs at its natural rate. Use as the control in a comparison.
    NoCap,
}

/// Pick the beat for a frame that arrived in beat `current`, with the previous beat `last`.
/// Returns the beat the frame should present on, and whether the thread sleeps.
pub fn schedule(policy: Policy, last: Option<u64>, current: u64, interval: u64) -> (u64, bool) {
    match policy {
        Policy::NoCap => (current, false),
        Policy::BeatFloor => (current + 1, true),
        Policy::SleepAhead => match last {
            Some(l) if l + interval > current => (l + interval, true),
            _ => (current, false),
        },
    }
}

pub struct Report {
    pub frames: u64,
    pub sleeps: u64,
    pub paced_ns: u64,
    pub total_ns: u64,
    pub buckets: [u64; 7],
    pub longest_ms: f64,
    pub overshoot_ms: f64,
}

pub fn bucket(ms: f64) -> usize {
    match ms {
        m if m < 17.0 => 0,
        m if m < 21.0 => 1,
        m if m < 26.0 => 2,
        m if m < 34.0 => 3,
        m if m < 51.0 => 4,
        m if m < 101.0 => 5,
        _ => 6,
    }
}

impl Report {
    pub fn fps(&self) -> f64 {
        1e9 * self.frames as f64 / self.total_ns as f64
    }

    pub fn row(&self, label: &str) -> String {
        let b = &self.buckets;
        format!(
            "{label:<22} {:>5.1} fps  {:>4} on-beat(<17) {:>4} 17-20 {:>4} 21-25 {:>4} 26-33 {:>4} 34-50 {:>4} 51-100 {:>3} >100  sleeps {:>4}  paced {:>5.0} ms  overshoot {:>4.1} ms",
            self.fps(), b[0], b[1], b[2], b[3], b[4], b[5], b[6], self.sleeps,
            self.paced_ns as f64 / 1e6, self.overshoot_ms
        )
    }
}

/// Model run: virtual clock, sleep lands `TIMER_GRANULARITY_NS` late minus the spin tail.
pub fn simulate(cost_ms: f64, frames: u64, interval: u64, tail_ns: u64, policy: Policy) -> Report {
    let overshoot = TIMER_GRANULARITY_NS.saturating_sub(tail_ns);
    let cost_ns = (cost_ms * 1e6) as u64;
    let mut t = 0u64;
    let mut last: Option<u64> = None;
    let mut r = new_report(frames);
    let mut prev: Option<u64> = None;
    let mut over = 0u64;
    for _ in 0..frames {
        let current = t / BEAT_NS;
        let (beat, sleep) = schedule(policy, last, current, interval);
        if sleep {
            let wait = beat * BEAT_NS - t;
            r.paced_ns += wait;
            r.sleeps += 1;
            t = beat * BEAT_NS + overshoot;
            over += overshoot;
        }
        last = Some(beat);
        if let Some(p) = prev {
            let ms = (t - p) as f64 / 1e6;
            r.buckets[bucket(ms)] += 1;
            r.longest_ms = r.longest_ms.max(ms);
        }
        prev = Some(t);
        t += cost_ns;
    }
    r.total_ns = t;
    // Overshoot per sleep, not per frame: frames that never sleep have no timer to land late.
    r.overshoot_ms = if r.sleeps > 0 { over as f64 / r.sleeps as f64 / 1e6 } else { 0.0 };
    r
}

/// Live run: real busy work, real sleeps, real spin tail, timed on this machine.
pub fn measure(cost_ms: f64, frames: u64, interval: u64, tail_ns: u64, policy: Policy) -> Report {
    let epoch = Instant::now();
    let mut last: Option<u64> = None;
    let mut r = new_report(frames);
    let mut prev: Option<Instant> = None;
    let mut over_ns = 0u64;
    for _ in 0..frames {
        // The frame's own work, timed by spinning so the cost is real.
        let work = Duration::from_nanos((cost_ms * 1e6) as u64);
        let until = Instant::now() + work;
        while Instant::now() < until {
            std::hint::spin_loop();
        }
        let now = Instant::now();
        let current = (now.duration_since(epoch).as_nanos() as u64) * 60 / 1_000_000_000;
        let (beat, sleep) = schedule(policy, last, current, interval);
        if sleep {
            let target = epoch + Duration::from_nanos(beat * BEAT_NS);
            let wait = target - now;
            r.paced_ns += wait.as_nanos() as u64;
            r.sleeps += 1;
            let tail = Duration::from_nanos(tail_ns);
            if wait > tail {
                std::thread::sleep(wait - tail);
                let mut spun = Instant::now();
                while spun < target {
                    std::hint::spin_loop();
                    spun = Instant::now();
                }
                over_ns += (spun - target).as_nanos() as u64;
            } else {
                std::thread::sleep(wait);
                over_ns += (Instant::now() - target).as_nanos() as u64;
            }
        }
        last = Some(beat);
        let present = Instant::now();
        if let Some(p) = prev {
            let ms = (present - p).as_nanos() as f64 / 1e6;
            r.buckets[bucket(ms)] += 1;
            r.longest_ms = r.longest_ms.max(ms);
        }
        prev = Some(present);
    }
    r.total_ns = prev.map(|p| p.duration_since(epoch).as_nanos() as u64).unwrap_or(0);
    r.overshoot_ms = if r.sleeps > 0 { over_ns as f64 / r.sleeps as f64 / 1e6 } else { 0.0 };
    r
}

fn new_report(frames: u64) -> Report {
    Report {
        frames,
        sleeps: 0,
        paced_ns: 0,
        total_ns: 0,
        buckets: [0; 7],
        longest_ms: 0.0,
        overshoot_ms: 0.0,
    }
}

pub fn run(args: &[String]) -> Result<(), String> {
    let cost = opt(args, "--cost").unwrap_or(20.0);
    let frames = opt_usize(args, "--frames").unwrap_or(300).max(2);
    let interval = opt_usize(args, "--interval").unwrap_or(1).max(1);
    let tail = if args.iter().any(|a| a == "--plain") { 0.0 } else { opt(args, "--tail").unwrap_or(SPIN_TAIL_NS as f64 / 1e6) };
    let tail_ns = (tail * 1e6) as u64;
    let sim = args.iter().any(|a| a == "--sim");

    println!("pacer: beat {} us, cost {cost} ms/frame, {frames} frames, interval {interval}, spin tail {tail} ms",
        BEAT_NS as f64 / 1000.0);
    let mut rows = Vec::new();
    for policy in [Policy::SleepAhead, Policy::BeatFloor, Policy::NoCap] {
        let r = if sim {
            simulate(cost, frames as u64, interval as u64, tail_ns, policy)
        } else {
            measure(cost, frames as u64, interval as u64, tail_ns, policy)
        };
        rows.push((policy, r));
    }
    for (p, r) in &rows {
        println!("{}", r.row(label(*p)));
    }
    // The goal is frames landing on the beat, not the highest frame rate: a rate above 60
    // means the cap is not holding, so an uncapped run is not a candidate. A CPU-bound cost
    // cannot be raised by pacing, only kept steady.
    let best = rows.iter()
        .filter(|(_, r)| r.fps() <= 61.0)
        .max_by(|(_, a), (_, b)| a.buckets[0].cmp(&b.buckets[0]).then(b.sleeps.cmp(&a.sleeps)))
        .map(|(p, r)| format!("{} at {:.1} fps, {} of {} frames on the beat, {} sleeps",
            label(*p), r.fps(), r.buckets[0], r.frames, r.sleeps))
        .ok_or("no policy holds the 60 fps cap at this cost")?;
    println!("best: {best}");
    println!("note: 16.7 ms is the beat, so on-beat includes 16.7 ms. Over 100 ms is a hitch; over 60 fps means the cap is not holding.");
    Ok(())
}

fn label(p: Policy) -> &'static str {
    match p {
        Policy::SleepAhead => "sleep-ahead",
        Policy::BeatFloor => "beat-floor",
        Policy::NoCap => "no-cap",
    }
}

fn opt(args: &[String], name: &str) -> Option<f64> {
    args.iter().position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
}

fn opt_usize(args: &[String], name: &str) -> Option<usize> {
    args.iter().position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fast_game_sleeps_to_every_beat_and_holds_60() {
        let r = simulate(10.0, 120, 1, 1_500_000, Policy::SleepAhead);
        assert!(r.fps() > 55.0 && r.fps() < 61.0, "fps {}", r.fps());
        assert!(r.sleeps > 100, "sleeps {}", r.sleeps);
        assert_eq!(r.buckets[6], 0);
    }

    #[test]
    fn a_cpu_bound_cost_runs_early_without_sleeping() {
        let r = simulate(25.0, 120, 1, 1_500_000, Policy::SleepAhead);
        assert_eq!(r.sleeps, 0, "a CPU-bound frame should not sleep");
        assert!(r.fps() > 38.0 && r.fps() < 42.0, "fps {}", r.fps());
    }

    #[test]
    fn the_beat_floor_adds_latency_on_a_cpu_bound_frame() {
        let ahead = simulate(25.0, 120, 1, 1_500_000, Policy::SleepAhead);
        let floor = simulate(25.0, 120, 1, 1_500_000, Policy::BeatFloor);
        assert!(floor.fps() < ahead.fps(), "floor {} vs ahead {}", floor.fps(), ahead.fps());
        assert!(floor.sleeps > ahead.sleeps);
    }

    #[test]
    fn the_spin_tail_recovers_the_timer_overshoot() {
        let plain = simulate(10.0, 120, 1, 0, Policy::SleepAhead);
        let tail = simulate(10.0, 120, 1, 1_500_000, Policy::SleepAhead);
        assert_eq!(plain.overshoot_ms.round(), 2.0);
        assert_eq!(tail.overshoot_ms.round(), 1.0);
    }

    #[test]
    fn a_two_beat_interval_spaces_two_beats() {
        let r = simulate(5.0, 120, 2, 1_500_000, Policy::SleepAhead);
        assert!(r.fps() > 30.0 && r.fps() < 33.0, "fps {}", r.fps());
    }
}
