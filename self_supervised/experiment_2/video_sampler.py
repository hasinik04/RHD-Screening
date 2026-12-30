import random
from collections import defaultdict
from torch.utils.data import Sampler

class VideoAwareBatchSampler(Sampler):

    def __init__(self, image_paths, batch_size=8, seed=42):

        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0
        self.groups = defaultdict(list)

        for index, path in enumerate(image_paths):

            video_id = path.stem.rsplit("_frame_", 1)[0]
            self.groups[video_id].append(index)

        if len(self.groups) < batch_size:
            raise ValueError("Not enough distinct videos")

        self.total_frames = len(image_paths)

    def __iter__(self):

        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1

        groups = {
            video: indices.copy()
            for video, indices in self.groups.items()
        }

        for indices in groups.values():
            rng.shuffle(indices)

        while len(groups) >= self.batch_size:

            videos = list(groups)
            rng.shuffle(videos)

            videos.sort(
                key=lambda v: len(groups[v]),
                reverse=True
            )

            selected = videos[:self.batch_size]
            batch = []

            for video in selected:

                batch.append(groups[video].pop())

                if not groups[video]:
                    del groups[video]

            yield batch

    def __len__(self):

        counts = [len(v) for v in self.groups.values()]
        batches = 0

        while len(counts) >= self.batch_size:

            counts.sort(reverse=True)

            for i in range(self.batch_size):
                counts[i] -= 1

            counts = [c for c in counts if c > 0]
            batches += 1

        return batches


if __name__ == "__main__":

    from pathlib import Path

    base = Path(__file__).resolve().parent
    paths = sorted((base / "frames").glob("*.png"))

    sampler = VideoAwareBatchSampler(paths)

    total_batches = 0
    used_indices = set()

    for batch in sampler:

        video_ids = [
            paths[i].stem.rsplit("_frame_", 1)[0]
            for i in batch
        ]

        assert len(batch) == 8
        assert len(set(video_ids)) == 8
        assert not used_indices.intersection(batch)

        used_indices.update(batch)
        total_batches += 1

    assert total_batches == len(sampler)

    print("Video-aware sampling test: PASSED")
    print("Total images:", len(paths))
    print("Distinct videos:", len(sampler.groups))
    print("Batch size:", sampler.batch_size)
    print("Total batches:", total_batches)
    print("Images used:", len(used_indices))
    print("Unused images:", len(paths) - len(used_indices))
    print("Repeated videos within batches: 0")
