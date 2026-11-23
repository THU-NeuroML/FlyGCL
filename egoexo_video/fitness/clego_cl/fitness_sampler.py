"""Single-pass Si-Blurry sampling for EgoExo-Fitness action classes."""

from operator import index
from random import Random


class OnlineBatchSampler:
    """Yield sample indices for one session. The DataLoader forms the batches."""

    def __init__(self, data_source, num_tasks, m, n, rnd_seed, batchsize=16, online_iter=1, cur_iter=0):
        self.classes = data_source.classes
        self.targets = data_source.targets
        if not 2 <= num_tasks <= len(self.classes):
            raise ValueError("Each session needs a home class and at least two sessions are required")
        if not (0 <= n <= 100 and 0 <= m <= 100):
            raise ValueError("n and m must be percentages between 0 and 100")
        if online_iter != 1 or batchsize < 1:
            raise ValueError("The single-pass protocol requires online_iter=1 and a positive batch size")

        rng = Random(rnd_seed)
        class_order = list(range(len(self.classes)))
        rng.shuffle(class_order)
        self.disjoint_num = round(len(class_order) * n / 100)
        self.blurry_num = len(class_order) - self.disjoint_num
        self.disjoint_classes = [[] for _ in range(num_tasks)]
        self.blurry_classes = [[] for _ in range(num_tasks)]
        home = [0] * len(class_order)
        for position, class_id in enumerate(class_order):
            session = position % num_tasks
            home[class_id] = session
            groups = self.disjoint_classes if position < self.disjoint_num else self.blurry_classes
            groups[session].append(class_id)

        # Sample the global recurring pool before splitting it among sessions.
        # This retains the requested fraction even for unequal class frequencies.
        recurring = set(class_order[self.disjoint_num:])
        eligible = []
        for sample_id, target in enumerate(self.targets):
            class_id = index(target)
            if not 0 <= class_id < len(class_order):
                raise ValueError(f"Sample {sample_id} has invalid class index {class_id}")
            if class_id in recurring:
                eligible.append(sample_id)
        move_count = round(len(eligible) * m / 100)
        moved = set(rng.sample(eligible, move_count))

        self.indices = [[] for _ in range(num_tasks)]
        for sample_id, target in enumerate(self.targets):
            session = home[target]
            if sample_id in moved:
                session = (session + rng.randrange(1, num_tasks)) % num_tasks
            self.indices[session].append(sample_id)
        for indices in self.indices:
            rng.shuffle(indices)
        self.set_task(cur_iter)

    def set_task(self, cur_iter):
        if not 0 <= cur_iter < len(self.indices):
            raise ValueError("Session index outside the stream")
        self.task = cur_iter

    def __iter__(self):
        return iter(self.indices[self.task])

    def __len__(self):
        return len(self.indices[self.task])
