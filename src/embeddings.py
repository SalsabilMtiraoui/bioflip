import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


def extract_embeddings(files, encoder, dataset_cls, zip_path,
                       transform, device, batch_size=32,
                       normalize=False):

    dataset = dataset_cls(zip_path, files, transform)
    loader = DataLoader(
        dataset, batch_size=batch_size,
        shuffle=False, num_workers=0
    )

    embeddings = []
    encoder.eval()

    with torch.inference_mode():
        for images in loader:
            features = encoder(images.to(device))
            embeddings.append(features.float().cpu())

    embeddings = torch.cat(embeddings)

    if normalize:
        embeddings = F.normalize(embeddings, dim=1)

    labels = np.array([f.split("/")[-2] for f in files])

    return embeddings.numpy(), labels

# Extract and save in batches (so it's resumable)
def extract_and_save_batches(files, split, encoder, dataset_cls,
                             zip_path, transform, device, output_dir,
                             batch_size=32, shard_size=5000,
                             normalize=False):

    save_dir = output_dir / f"embeddings_{split}"
    save_dir.mkdir(parents=True, exist_ok=True)

    for start in range(0, len(files), shard_size):
        end = min(start + shard_size, len(files))
        shard_path = save_dir / f"shard_{start:07d}.npz"

        if shard_path.exists():
            print(f"Skipping {start}-{end}: already saved")
            continue

        print(f"Processing {split}: {start}-{end} of {len(files)}")

        X, y = extract_embeddings(
            files[start:end], encoder, dataset_cls,
            zip_path, transform, device,
            batch_size, normalize
        )

        np.savez(shard_path, embeddings=X, labels=y)
        print(f"Saved: {shard_path.name}")

    print(f"Finished {split}!")

# Load embeddings from files saved
def load_all_embeddings(split, output_dir):
    save_dir = output_dir / f"embeddings_{split}"
    shard_files = sorted(save_dir.glob("shard_*.npz"))

    if not shard_files:
        raise FileNotFoundError(f"No shards found in {save_dir}")

    embeddings, labels = [], []

    for file in shard_files:
        with np.load(file) as data:
            embeddings.append(data["embeddings"])
            labels.append(data["labels"])

    return np.concatenate(embeddings), np.concatenate(labels)
