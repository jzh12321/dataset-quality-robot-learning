"""How varied are the images a policy is trained on?

Every other characteristic in this study is a statistic of the actions, which
says nothing about the perceptual problem a vision policy actually faces. Two
datasets with identical action statistics can show the scene from a narrow or a
wide range of configurations, and that difference is invisible to the rest of
the feature set.

Two numbers are reported because they answer different questions:

``total_variance``   how far the frames spread in embedding space at all.
``effective_rank``   the participation ratio of the embedding covariance -- how
                     many directions that spread actually uses. A dataset can
                     have large variance concentrated in one direction, which is
                     far less coverage than the same variance spread over many.
"""

import numpy as np


def image_embedding(frames, *, size=16, components=32, seed=0) -> np.ndarray:
    """Compact embedding of uint8 frames: downsample to grey, then PCA.

    Deliberately not a pretrained network. The measure should describe the data,
    not a particular encoder's view of it, and a learned encoder would make the
    characterization depend on a model choice the study is trying to vary.
    """
    frames = np.asarray(frames)
    grey = frames.astype(np.float32).mean(axis=-1)
    n, h, w = grey.shape
    block_h, block_w = max(1, h // size), max(1, w // size)
    small = grey[:, :block_h * size, :block_w * size]
    small = small.reshape(n, size, block_h, size, block_w).mean(axis=(2, 4))
    flat = small.reshape(n, -1) / 255.0
    flat = flat - flat.mean(0, keepdims=True)
    components = min(components, min(flat.shape) - 1)
    if components < 1:
        return flat
    _, _, vt = np.linalg.svd(flat, full_matrices=False)
    return flat @ vt[:components].T


def visual_diversity(embedding) -> dict:
    """Total spread and effective dimensionality of an embedding."""
    embedding = np.asarray(embedding, dtype=np.float64)
    centred = embedding - embedding.mean(0, keepdims=True)
    eigenvalues = np.linalg.eigvalsh(np.cov(centred.T))
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    total = float(eigenvalues.sum())
    # Participation ratio: equals D when variance is spread evenly over D
    # directions, and 1 when it all lies along a single one.
    effective = float(total ** 2 / np.sum(eigenvalues ** 2)) if total > 0 else 0.0
    return {"total_variance": total, "effective_rank": effective}
