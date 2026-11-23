from types import SimpleNamespace
import unittest

from fitness.clego_cl.fitness_sampler import OnlineBatchSampler


class FitnessSamplerTests(unittest.TestCase):
    def setUp(self):
        self.dataset = SimpleNamespace(
            classes=[f"action-{i}" for i in range(12)],
            targets=[label for label in range(12) for _ in range(15 + label)],
        )

    def test_four_sessions_preserve_each_sample_and_move_only_recurring_actions(self):
        for seed in (42, 43, 44):
            with self.subTest(seed=seed):
                sampler = OnlineBatchSampler(self.dataset, num_tasks=4, n=50, m=30, rnd_seed=seed)
                self.assertEqual((sampler.disjoint_num, sampler.blurry_num), (6, 6))
                recurring = {c for group in sampler.blurry_classes for c in group}
                disjoint = {c for group in sampler.disjoint_classes for c in group}
                self.assertEqual((len(disjoint), len(recurring)), (6, 6))
                self.assertFalse(recurring & disjoint)
                homes = {}
                for session in range(4):
                    classes = sampler.disjoint_classes[session] + sampler.blurry_classes[session]
                    self.assertEqual(len(classes), 3)
                    homes.update((label, session) for label in classes)

                sample_ids = []
                moved = 0
                for session in range(4):
                    sampler.set_task(session)
                    self.assertEqual(list(sampler), sampler.indices[session])
                    self.assertEqual(len(sampler), len(sampler.indices[session]))
                    for sample_id in sampler:
                        sample_ids.append(sample_id)
                        label = self.dataset.targets[sample_id]
                        if homes[label] != session:
                            self.assertIn(label, recurring)
                            moved += 1
                self.assertEqual(sorted(sample_ids), list(range(len(self.dataset.targets))))
                eligible = sum(label in recurring for label in self.dataset.targets)
                self.assertEqual(moved, round(eligible * 0.30))

    def test_stream_is_seeded_and_independent_of_batch_size(self):
        def stream(seed, batch_size):
            return OnlineBatchSampler(self.dataset, 4, 30, 50, seed, batchsize=batch_size).indices

        self.assertEqual(stream(42, 1), stream(42, 32))
        self.assertNotEqual(stream(42, 1), stream(43, 1))
