// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Session-aware admission for multi-turn sessions.
//!
//! When the KV cache cannot hold every live session, prefixes are evicted
//! and recomputed every turn. The gate admits a new session only when its
//! estimated KV need fits in the cluster's KV budget next to the sessions
//! already admitted. An admitted session keeps its reservation while it
//! waits on a tool, and while its prefix is evicted: the reservation
//! describes what the session will need, not what the cache holds now.
//!
//! With [`SessionReserve::Current`], a session's reservation grows turn by
//! turn. A session whose next turn no longer fits is parked: its reservation
//! is released and its next turn waits until capacity frees. Parked sessions
//! are readmitted before new ones, in the order they were parked.
//!
//! The budget follows the fleet. When a worker is added or reclaimed, the
//! budget changes at once; sessions already admitted are not evicted, but
//! no further session is admitted, and with parking a session over the new
//! budget parks at its next turn.

use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// What a session reserves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionReserve {
    /// The context of the turn about to run (input plus output). The
    /// reservation grows every turn, and a turn that does not fit parks the
    /// session.
    #[default]
    Current,
    /// The largest context the session will ever reach, reserved at its
    /// first turn and held to its end. Never parks.
    Peak,
}

/// Session admission configuration.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionAdmissionConfig {
    /// Fraction of the fleet's KV capacity (blocks × block size, summed over
    /// workers and attention-DP ranks) that admitted sessions may reserve.
    #[serde(default = "default_kv_fraction")]
    pub kv_fraction: f64,
    #[serde(default)]
    pub reserve: SessionReserve,
}

fn default_kv_fraction() -> f64 {
    1.0
}

impl Default for SessionAdmissionConfig {
    fn default() -> Self {
        Self {
            kv_fraction: default_kv_fraction(),
            reserve: SessionReserve::default(),
        }
    }
}

impl SessionAdmissionConfig {
    pub fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.kv_fraction.is_finite() && self.kv_fraction > 0.0,
            "session_admission.kv_fraction must be finite and positive"
        );
        Ok(())
    }
}

/// Counters for one run with session admission.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize)]
pub struct SessionAdmissionStats {
    /// Sessions admitted, each counted once.
    pub admitted_sessions: usize,
    /// Sessions that waited before their first turn.
    pub delayed_sessions: usize,
    /// Times a session was parked between turns.
    pub parks: usize,
    /// Virtual time new sessions waited for admission, summed.
    pub admission_wait_ms: f64,
    /// Virtual time parked sessions waited for readmission, summed.
    pub park_wait_ms: f64,
    /// Largest number of tokens reserved at once.
    pub peak_reserved_tokens: usize,
    /// Smallest and largest budget in effect during the run, in tokens.
    pub min_budget_tokens: usize,
    pub max_budget_tokens: usize,
}

#[derive(Debug, Clone, Copy)]
struct Held {
    session: usize,
    turn: usize,
    since_ms: f64,
}

/// The gate. Sessions are indexed as the workload driver indexes them, and
/// `needs[session][turn]` is the KV the session reserves to run that turn.
#[derive(Debug)]
pub(crate) struct SessionGate {
    config: SessionAdmissionConfig,
    needs: Vec<Vec<usize>>,
    budget_tokens: Option<usize>,
    reserved: FxHashMap<usize, usize>,
    reserved_total: usize,
    ever_admitted: Vec<bool>,
    waiting: VecDeque<Held>,
    parked: VecDeque<Held>,
    held: Vec<bool>,
    stats: SessionAdmissionStats,
}

impl SessionGate {
    /// `contexts[session][turn]` is the session's context once that turn has
    /// run: its full prompt plus its output.
    pub(crate) fn new(config: SessionAdmissionConfig, contexts: Vec<Vec<usize>>) -> Self {
        let needs: Vec<Vec<usize>> = match config.reserve {
            SessionReserve::Current => contexts,
            SessionReserve::Peak => contexts
                .into_iter()
                .map(|turns| {
                    let peak = turns.iter().copied().max().unwrap_or(0);
                    vec![peak; turns.len()]
                })
                .collect(),
        };
        let sessions = needs.len();
        Self {
            config,
            needs,
            budget_tokens: None,
            reserved: FxHashMap::default(),
            reserved_total: 0,
            ever_admitted: vec![false; sessions],
            waiting: VecDeque::new(),
            parked: VecDeque::new(),
            held: vec![false; sessions],
            stats: SessionAdmissionStats::default(),
        }
    }

    pub(crate) fn stats(&self) -> SessionAdmissionStats {
        self.stats
    }

    pub(crate) fn has_held(&self) -> bool {
        !self.waiting.is_empty() || !self.parked.is_empty()
    }

    fn need(&self, session: usize, turn: usize) -> usize {
        self.needs[session].get(turn).copied().unwrap_or(0)
    }

    fn fits(&self, extra: usize) -> bool {
        // An empty reservation admits anything, so one oversized session
        // runs alone instead of waiting forever.
        self.reserved_total == 0
            || self
                .budget_tokens
                .is_none_or(|budget| self.reserved_total + extra <= budget)
    }

    fn reserve(&mut self, session: usize, tokens: usize) {
        let old = self.reserved.insert(session, tokens).unwrap_or(0);
        self.reserved_total = self.reserved_total - old + tokens;
        self.stats.peak_reserved_tokens = self.stats.peak_reserved_tokens.max(self.reserved_total);
    }

    fn release(&mut self, session: usize) {
        if let Some(old) = self.reserved.remove(&session) {
            self.reserved_total -= old;
        }
    }

    /// Set the budget from the fleet's KV capacity. Returns sessions that
    /// may now run.
    pub(crate) fn set_capacity(&mut self, capacity_tokens: usize, now_ms: f64) -> Vec<usize> {
        let budget = (capacity_tokens as f64 * self.config.kv_fraction).floor() as usize;
        if self.budget_tokens == Some(budget) {
            return Vec::new();
        }
        self.stats.min_budget_tokens = match self.budget_tokens {
            None => budget,
            Some(_) => self.stats.min_budget_tokens.min(budget),
        };
        self.stats.max_budget_tokens = self.stats.max_budget_tokens.max(budget);
        self.budget_tokens = Some(budget);
        self.release_held(now_ms)
    }

    /// Decide whether `session` may run `turn` now. A refused session is
    /// held by the gate and handed back by a later call that frees capacity.
    pub(crate) fn admit(&mut self, session: usize, turn: usize, now_ms: f64) -> bool {
        if self.held[session] {
            return false;
        }
        let need = self.need(session, turn);
        match self.reserved.get(&session).copied() {
            None => {
                // New sessions queue behind every held session, in order.
                if !self.has_held() && self.fits(need) {
                    self.admit_new(session, need);
                    return true;
                }
                self.held[session] = true;
                if self.ever_admitted[session] {
                    self.parked.push_back(Held {
                        session,
                        turn,
                        since_ms: now_ms,
                    });
                } else {
                    self.waiting.push_back(Held {
                        session,
                        turn,
                        since_ms: now_ms,
                    });
                }
                false
            }
            Some(current) if need <= current => true,
            Some(current) => {
                if self.fits(need - current) {
                    self.reserve(session, need);
                    return true;
                }
                // Park: give the reservation back and wait for room.
                self.release(session);
                self.held[session] = true;
                self.stats.parks += 1;
                self.parked.push_back(Held {
                    session,
                    turn,
                    since_ms: now_ms,
                });
                false
            }
        }
    }

    fn admit_new(&mut self, session: usize, need: usize) {
        if !self.ever_admitted[session] {
            self.ever_admitted[session] = true;
            self.stats.admitted_sessions += 1;
        }
        self.reserve(session, need);
    }

    /// The session ran its last turn or failed. Returns sessions that may
    /// now run.
    pub(crate) fn on_session_end(&mut self, session: usize, now_ms: f64) -> Vec<usize> {
        self.release(session);
        self.release_held(now_ms)
    }

    /// After a refusal: a park gave a reservation back, which may let held
    /// sessions in. Returns sessions that may now run.
    pub(crate) fn release_after_park(&mut self, now_ms: f64) -> Vec<usize> {
        self.release_held(now_ms)
    }

    /// Admit held sessions, parked ones first, while the front one fits.
    fn release_held(&mut self, now_ms: f64) -> Vec<usize> {
        let mut released = Vec::new();
        loop {
            let (queue_is_parked, front) = match (self.parked.front(), self.waiting.front()) {
                (Some(front), _) => (true, *front),
                (None, Some(front)) => (false, *front),
                (None, None) => break,
            };
            let need = self.need(front.session, front.turn);
            if !self.fits(need) {
                break;
            }
            if queue_is_parked {
                self.parked.pop_front();
                self.stats.park_wait_ms += now_ms - front.since_ms;
            } else {
                self.waiting.pop_front();
                self.stats.delayed_sessions += 1;
                self.stats.admission_wait_ms += now_ms - front.since_ms;
            }
            self.held[front.session] = false;
            self.admit_new(front.session, need);
            released.push(front.session);
        }
        released
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gate(reserve: SessionReserve, contexts: Vec<Vec<usize>>, capacity: usize) -> SessionGate {
        let mut gate = SessionGate::new(
            SessionAdmissionConfig {
                kv_fraction: 1.0,
                reserve,
            },
            contexts,
        );
        assert!(gate.set_capacity(capacity, 0.0).is_empty());
        gate
    }

    #[test]
    fn new_sessions_wait_in_order_until_capacity_frees() {
        let mut gate = gate(SessionReserve::Current, vec![vec![40, 80]; 3], 100);
        assert!(gate.admit(0, 0, 0.0));
        assert!(gate.admit(1, 0, 0.0));
        assert!(!gate.admit(2, 0, 1.0), "80 reserved, 40 more does not fit");
        assert!(gate.has_held());
        // Session 0 ends: session 2 is admitted.
        assert_eq!(gate.on_session_end(0, 5.0), vec![2]);
        assert!(gate.admit(2, 0, 5.0));
        let stats = gate.stats();
        assert_eq!(stats.admitted_sessions, 3);
        assert_eq!(stats.delayed_sessions, 1);
        assert_eq!(stats.admission_wait_ms, 4.0);
        assert_eq!(stats.peak_reserved_tokens, 80);
    }

    #[test]
    fn a_growing_session_parks_and_is_readmitted_first() {
        let mut gate = gate(
            SessionReserve::Current,
            vec![vec![40, 80], vec![40, 80], vec![10]],
            120,
        );
        assert!(gate.admit(0, 0, 0.0));
        assert!(gate.admit(1, 0, 0.0));
        // Session 0's second turn needs 80: 80 + 40 fits.
        assert!(gate.admit(0, 1, 1.0));
        // Session 1's second turn needs 80: 80 + 80 does not fit, so it parks
        // and gives its 40 back.
        assert!(!gate.admit(1, 1, 2.0));
        assert!(gate.release_after_park(2.0).is_empty());
        // A new session queues behind the parked one even though it fits.
        assert!(!gate.admit(2, 0, 3.0));
        assert_eq!(gate.on_session_end(0, 6.0), vec![1, 2]);
        assert!(gate.admit(1, 1, 6.0));
        assert!(gate.admit(2, 0, 6.0));
        let stats = gate.stats();
        assert_eq!(stats.parks, 1);
        assert_eq!(stats.park_wait_ms, 4.0);
        assert_eq!(stats.admission_wait_ms, 3.0);
    }

    #[test]
    fn peak_reserves_the_largest_context_up_front_and_never_parks() {
        let mut gate = gate(SessionReserve::Peak, vec![vec![10, 60], vec![10, 60]], 100);
        assert!(gate.admit(0, 0, 0.0));
        assert!(
            !gate.admit(1, 0, 0.0),
            "60 + 60 exceeds 100 although 10 + 10 fits"
        );
        assert!(gate.admit(0, 1, 1.0));
        assert_eq!(gate.stats().parks, 0);
    }

    #[test]
    fn an_oversized_session_runs_alone() {
        let mut gate = gate(SessionReserve::Current, vec![vec![500], vec![10]], 100);
        assert!(gate.admit(0, 0, 0.0));
        assert!(!gate.admit(1, 0, 0.0));
        assert_eq!(gate.on_session_end(0, 1.0), vec![1]);
    }

    #[test]
    fn a_smaller_fleet_admits_nothing_new_and_a_larger_one_releases() {
        let mut gate = gate(SessionReserve::Current, vec![vec![50]; 3], 100);
        assert!(gate.admit(0, 0, 0.0));
        assert!(gate.set_capacity(60, 1.0).is_empty());
        assert!(!gate.admit(1, 0, 1.0));
        assert_eq!(gate.set_capacity(150, 2.0), vec![1]);
        let stats = gate.stats();
        assert_eq!(
            (stats.min_budget_tokens, stats.max_budget_tokens),
            (60, 150)
        );
    }

    #[test]
    fn kv_fraction_scales_the_budget() {
        let mut gate = SessionGate::new(
            SessionAdmissionConfig {
                kv_fraction: 0.5,
                reserve: SessionReserve::Current,
            },
            vec![vec![40]; 2],
        );
        gate.set_capacity(100, 0.0);
        assert!(gate.admit(0, 0, 0.0));
        assert!(!gate.admit(1, 0, 0.0));
        assert!(
            SessionAdmissionConfig {
                kv_fraction: 0.0,
                reserve: SessionReserve::Current
            }
            .validate()
            .is_err()
        );
    }
}
