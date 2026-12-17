// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Trace-driven worker availability for aggregated replay.
//!
//! An availability trace adds workers to the fleet and takes them away at
//! fixed virtual times, as when a batch scheduler lends idle nodes and later
//! reclaims them. A reclaim either removes workers at once, interrupting the
//! requests they run, or drains them: no new placements, in-flight work
//! finishes. An interrupted request can be failed or restarted from its
//! original prompt on a surviving worker.

use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// One change to the fleet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum WorkerAvailabilityAction {
    /// Start `count` new workers. They obey the topology's startup delay.
    Add { count: usize },
    /// Remove these workers at once. Their in-flight requests are interrupted
    /// and follow the [`WorkerRecoveryPolicy`].
    Reclaim { worker_ids: Vec<usize> },
    /// Stop placing on these workers and remove each once it drains. In-flight
    /// requests finish, so a worker may outlive the reclaim time. An
    /// optimistic bound, not a deployable preemption policy.
    ReclaimGracefully { worker_ids: Vec<usize> },
}

/// A fleet change at a virtual time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkerAvailabilityEvent {
    pub time_ms: f64,
    #[serde(flatten)]
    pub change: WorkerAvailabilityAction,
}

/// What happens to a request whose worker is reclaimed under it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerRecoveryMode {
    /// The request ends as failed.
    #[default]
    None,
    /// The request starts again from its original prompt, keeping its
    /// arrival time and identity. Partial output is discarded.
    Restart,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct WorkerRecoveryPolicy {
    pub mode: WorkerRecoveryMode,
    /// Restarts allowed per request before it fails.
    pub max_restarts: usize,
}

/// Counters for one run with an availability trace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub struct WorkerAvailabilityStats {
    pub added_workers: usize,
    pub reclaimed_workers: usize,
    pub reclaim_events: usize,
    /// Request executions cut short by an immediate reclaim.
    pub interrupted_attempts: usize,
    pub restarted_attempts: usize,
    /// Requests that ended as failed because of a reclaim.
    pub permanently_failed_requests: usize,
}

pub(crate) fn validate_events(events: &[WorkerAvailabilityEvent]) -> anyhow::Result<()> {
    let mut previous = 0.0;
    for (index, event) in events.iter().enumerate() {
        anyhow::ensure!(
            event.time_ms.is_finite() && event.time_ms >= previous,
            "availability events need finite, nonnegative, nondecreasing times (event {index})"
        );
        match &event.change {
            WorkerAvailabilityAction::Add { count } => {
                anyhow::ensure!(*count > 0, "availability event {index} adds no workers");
            }
            WorkerAvailabilityAction::Reclaim { worker_ids }
            | WorkerAvailabilityAction::ReclaimGracefully { worker_ids } => {
                anyhow::ensure!(
                    !worker_ids.is_empty(),
                    "availability event {index} reclaims no workers"
                );
                let unique = worker_ids.iter().collect::<BTreeSet<_>>();
                anyhow::ensure!(
                    unique.len() == worker_ids.len(),
                    "availability event {index} names a worker twice"
                );
            }
        }
        previous = event.time_ms;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reclaim_json_round_trip() {
        let input = r#"{"time_ms":200000.0,"action":"reclaim","worker_ids":[4,5,6,7]}"#;
        let parsed: WorkerAvailabilityEvent = serde_json::from_str(input).unwrap();
        assert_eq!(
            parsed.change,
            WorkerAvailabilityAction::Reclaim {
                worker_ids: vec![4, 5, 6, 7]
            }
        );
        validate_events(std::slice::from_ref(&parsed)).unwrap();
        let text = serde_json::to_string(&parsed).unwrap();
        assert_eq!(
            serde_json::from_str::<WorkerAvailabilityEvent>(&text).unwrap(),
            parsed
        );
    }

    #[test]
    fn rejects_out_of_order_empty_and_duplicate_events() {
        let add = |time_ms| WorkerAvailabilityEvent {
            time_ms,
            change: WorkerAvailabilityAction::Add { count: 1 },
        };
        assert!(validate_events(&[add(5.0), add(4.0)]).is_err());
        assert!(validate_events(&[add(f64::NAN)]).is_err());
        let reclaim = |worker_ids| WorkerAvailabilityEvent {
            time_ms: 1.0,
            change: WorkerAvailabilityAction::Reclaim { worker_ids },
        };
        assert!(validate_events(&[reclaim(vec![])]).is_err());
        assert!(validate_events(&[reclaim(vec![1, 1])]).is_err());
        assert!(
            validate_events(&[WorkerAvailabilityEvent {
                time_ms: 0.0,
                change: WorkerAvailabilityAction::Add { count: 0 },
            }])
            .is_err()
        );
    }
}
