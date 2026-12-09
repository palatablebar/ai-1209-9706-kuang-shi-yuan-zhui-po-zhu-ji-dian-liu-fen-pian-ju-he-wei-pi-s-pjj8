from __future__ import annotations

import unittest

from cone_crush_align.crusher_wal_repo.service import DEFAULT_POLICY
from cone_crush_align.ore_pad_filter import build_scale_lock, filter_and_scale_readings
from cone_crush_align.quarry_batch_split import CrusherReading, TimeWindowSpec, ingest_and_slice
from cone_crush_align.shard_overload_risk import (
    SHARE_CORRUPT,
    SHARE_NORMAL,
    SHARE_TRAMP_IRON,
    SHARE_ZERO_VARIANCE,
    ShardRiskConfig,
    begin_shard_risk,
    compute_shard_risk,
    finalize_shard_risk,
    observe_shard_risk,
)
from cone_crush_align.tramp_iron_gate import evaluate_shard_health


class TestShardOverloadRisk(unittest.TestCase):
    def _rows(self) -> list[CrusherReading]:
        return [
            CrusherReading("CR-1", "S-NORM", "N1", 1000, 24.0, 420.0, 8.5, 950.0, 0.3, 1.0),
            CrusherReading("CR-1", "S-NORM", "N2", 1001, 25.0, 430.0, 8.6, 960.0, 0.5, 1.0),
            CrusherReading("CR-1", "S-NORM", "N3", 1002, 23.5, 415.0, 8.4, 940.0, 0.4, 1.0),
            CrusherReading("CR-1", "S-SURGE", "T1", 1003, 24.0, 920.0, 14.0, 950.0, 0.95, 1.0),
            CrusherReading("CR-1", "S-ZERO", "Z1", 1004, 24.0, 420.0, 8.5, 950.0, 0.9, 1.0),
            CrusherReading("CR-1", "S-ZERO", "Z2", 1005, 24.0, 420.0, 8.5, 950.0, 0.9, 1.0),
            CrusherReading("CR-1", "S-BAD", "B1", 1006, -999.0, 420.0, 8.5, 950.0, 0.9, 1.0),
        ]

    def _filter(self, rows):
        lock = build_scale_lock(DEFAULT_POLICY)
        return filter_and_scale_readings(rows, lock)

    def test_tramp_iron_and_zero_variance_shards_do_not_shift_normal_risk(self) -> None:
        rows = self._rows()
        health = evaluate_shard_health(self._filter(rows).scaled_readings)
        poisoned = compute_shard_risk(self._filter(rows).scaled_readings, DEFAULT_POLICY, health)

        clean_rows = [r for r in rows if r.shard_id == "S-NORM"]
        clean_health = evaluate_shard_health(self._filter(clean_rows).scaled_readings)
        clean = compute_shard_risk(self._filter(clean_rows).scaled_readings, DEFAULT_POLICY, clean_health)

        self.assertEqual(poisoned.updates["S-NORM"].risk, clean.updates["S-NORM"].risk)
        self.assertEqual(poisoned.updates["S-NORM"].local_risk, clean.updates["S-NORM"].local_risk)
        self.assertEqual(poisoned.updates["S-NORM"].shared_risk, clean.updates["S-NORM"].shared_risk)
        self.assertEqual(
            poisoned.updates["S-NORM"].predicted_risk,
            clean.updates["S-NORM"].predicted_risk,
        )

        self.assertTrue(poisoned.updates["S-SURGE"].tramp_iron)
        self.assertTrue(poisoned.updates["S-ZERO"].zero_variance)
        self.assertFalse(poisoned.updates["S-SURGE"].eligible)
        self.assertFalse(poisoned.updates["S-ZERO"].eligible)
        self.assertNotIn("S-SURGE", poisoned.eligible_shards)
        self.assertNotIn("S-ZERO", poisoned.eligible_shards)
        # Excluded shards still publish their own local risk.
        self.assertEqual(poisoned.updates["S-SURGE"].risk, poisoned.updates["S-SURGE"].local_risk)
        self.assertEqual(poisoned.updates["S-ZERO"].risk, poisoned.updates["S-ZERO"].local_risk)
        self.assertEqual(poisoned.updates["S-SURGE"].pooled_count, 0)

    def test_all_share_eligible_shards_receive_the_same_pooled_risk(self) -> None:
        result = compute_shard_risk(self._filter(self._rows()).scaled_readings, DEFAULT_POLICY)
        pooled = result.risk_values()
        for sid in ("S-NORM",):
            self.assertEqual(pooled[sid], result.pooled_risk)
        # Excluded shards keep their local value instead of the pool.
        for sid in result.excluded_shards:
            item = result.updates[sid]
            self.assertEqual(item.risk, 0.0 if item.local_risk is None else item.local_risk)

    def test_sliced_and_whole_batch_risk_are_bit_identical(self) -> None:
        rows = self._rows()
        whole = compute_shard_risk(self._filter(rows).scaled_readings, DEFAULT_POLICY)

        spec = TimeWindowSpec("b-risk", 1000, 1010, batch_size=2, pad_to_multiple=True)
        sliced = ingest_and_slice(rows, spec)
        lock = build_scale_lock(DEFAULT_POLICY)
        tracker = begin_shard_risk(DEFAULT_POLICY)
        for sl in sliced.slices:
            observe_shard_risk(
                tracker, filter_and_scale_readings(sl.readings, lock).scaled_readings, DEFAULT_POLICY, sl.slice_index
            )
        chunked = finalize_shard_risk(tracker)

        self.assertEqual(whole.risk_values(), chunked.risk_values())
        self.assertEqual(whole.shared_risk_values(), chunked.shared_risk_values())
        self.assertEqual(whole.pooled_risk, chunked.pooled_risk)
        self.assertEqual(whole.masked_shards, chunked.masked_shards)
        self.assertEqual(whole.alarm_shards, chunked.alarm_shards)
        self.assertEqual(whole.eligible_shards, chunked.eligible_shards)
        for sid in whole.updates:
            self.assertEqual(whole.updates[sid].local_risk, chunked.updates[sid].local_risk)
            self.assertEqual(whole.updates[sid].active_count, chunked.updates[sid].active_count)

    def test_zero_variance_requires_minimum_shot_count(self) -> None:
        rows = [CrusherReading("CR-1", "S-ONE", "P1", 1000, 24.0, 420.0, 8.5, 950.0, 0.5, 1.0)]
        result = compute_shard_risk(self._filter(rows).scaled_readings, DEFAULT_POLICY)
        self.assertTrue(result.updates["S-ONE"].eligible)
        self.assertEqual(result.updates["S-ONE"].reason, SHARE_NORMAL)

    def test_fully_corrupt_shard_is_reported_without_influencing_pool(self) -> None:
        rows = self._rows()
        result = compute_shard_risk(self._filter(rows).scaled_readings, DEFAULT_POLICY)
        bad = result.updates["S-BAD"]
        self.assertFalse(bad.eligible)
        self.assertEqual(bad.reason, SHARE_CORRUPT)
        self.assertEqual(result.pooled_count, 3)
        self.assertIn("S-BAD", result.excluded_shards)
        self.assertEqual(bad.risk, 0.0)

    def test_alarm_mask_is_flagged_when_pooling_hides_local_risk(self) -> None:
        rows = [
            CrusherReading("CR-1", "S-CALM1", "C1", 1000, 25.0, 430.0, 8.6, 960.0, 0.05, 1.0),
            CrusherReading("CR-1", "S-CALM2", "C2", 1001, 24.0, 420.0, 8.5, 950.0, 0.05, 1.0),
            CrusherReading("CR-1", "S-CALM3", "C3", 1002, 23.0, 412.0, 8.4, 940.0, 0.05, 1.0),
            CrusherReading("CR-1", "S-HOT", "H1", 1003, 23.5, 418.0, 8.5, 945.0, 1.0, 1.0),
            CrusherReading("CR-1", "S-HOT", "H2", 1004, 24.5, 422.0, 8.6, 955.0, 1.0, 1.0),
        ]
        result = compute_shard_risk(
            self._filter(rows).scaled_readings,
            DEFAULT_POLICY,
            config=ShardRiskConfig(alarm_threshold=0.72),
        )
        hot = result.updates["S-HOT"]
        self.assertTrue(hot.eligible)
        self.assertLess(hot.shared_risk, 0.72)
        self.assertTrue(hot.masked)
        self.assertGreaterEqual(hot.risk, 0.72)
        self.assertIn("S-HOT", result.masked_shards)
        self.assertIn("S-HOT", result.alarm_shards)
        self.assertIsNotNone(hot.exposure)

    def test_gate_assessment_constrains_sharing_even_without_derived_counters(self) -> None:
        rows = [CrusherReading("CR-1", "S-A", "A1", 1000, 24.0, 420.0, 8.5, 950.0, 0.5, 1.0),
                CrusherReading("CR-1", "S-A", "A2", 1001, 24.2, 421.0, 8.5, 950.0, 0.5, 1.0)]
        health = evaluate_shard_health(self._filter(rows).scaled_readings)
        result = compute_shard_risk(self._filter(rows).scaled_readings, DEFAULT_POLICY, health)
        self.assertTrue(result.updates["S-A"].eligible)
        self.assertEqual(result.updates["S-A"].reason, SHARE_NORMAL)
        self.assertEqual(len(result.eligible_shards), 1)

    def test_quarantined_gate_disposition_blocks_sharing(self) -> None:
        rows = [CrusherReading("CR-1", "S-Q", "Q1", 1000, 24.0, 420.0, 8.5, 950.0, 0.5, 1.0),
                CrusherReading("CR-1", "S-Q", "Q2", 1001, 24.2, 421.0, 8.5, 950.0, 0.5, 1.0)]
        lock = build_scale_lock(DEFAULT_POLICY)
        filt = filter_and_scale_readings(rows, lock)
        # Simulate the gate quarantining the shard for external reasons.
        from cone_crush_align.tramp_iron_gate.contracts import ShardHealthAssessment

        forced = {
            "S-Q": ShardHealthAssessment("S-Q", 2, 2, 0, 0.0, 0.0, 0.0, 0.0, "QUARANTINED", "operator_hold")
        }
        result = compute_shard_risk(filt.scaled_readings, DEFAULT_POLICY, forced)
        self.assertFalse(result.updates["S-Q"].eligible)
        self.assertEqual(result.updates["S-Q"].reason, SHARE_CORRUPT)
        self.assertEqual(result.pooled_risk, None)

    def test_invalid_config_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ShardRiskConfig(alarm_threshold=0.0)
        with self.assertRaises(ValueError):
            ShardRiskConfig(min_variance_samples=0)
        with self.assertRaises(ValueError):
            ShardRiskConfig(zero_variance_epsilon=-1.0)


if __name__ == "__main__":
    unittest.main()
