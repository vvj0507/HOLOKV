import unittest

from holokv.selective_fold import selective_partition


class SelectivePartitionTests(unittest.TestCase):
    def test_keeps_high_salience_tokens_and_hits_target_slot_count(self):
        retained, group_ids, fold_slots = selective_partition(
            [0.1, 9.0, 0.2, 8.0, 0.3, 7.0, 0.4, 6.0],
            target_slot_count=4,
        )

        self.assertEqual(retained, [1, 3])
        self.assertEqual(len(group_ids), 6)
        self.assertEqual(fold_slots, 2)
        self.assertEqual(set(group_ids), {0, 1})
        self.assertEqual(len(retained) + fold_slots, 4)

    def test_full_budget_preserves_every_token(self):
        retained, group_ids, fold_slots = selective_partition([1.0, 2.0, 3.0], 3)

        self.assertEqual(retained, [0, 1, 2])
        self.assertEqual(group_ids, [])
        self.assertEqual(fold_slots, 0)

    def test_rejects_invalid_target_budget(self):
        with self.assertRaises(ValueError):
            selective_partition([1.0, 2.0], 0)


if __name__ == "__main__":
    unittest.main()
