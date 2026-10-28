"""How much do experts disagree when the world looks the same?

This is the dataset property that should break a deterministic policy. Where
several different actions are all correct for one observation, a model trained
with MSE converges to their mean, and the mean of two correct opposite pushes is
a wrong one.

In principle the squared measure bounds what a deterministic policy can
achieve: if the actions at observations indistinguishable from ``o`` have
standard deviation ``s``, no single-valued function of ``o`` reaches mean
squared error below ``s**2``. In practice the bound is loose, because nearest
neighbours in any finite embedding are merely nearby rather than
indistinguishable, so genuine state differences inflate the spread.

Read it as a relative characteristic and nothing more. Do not report
``multimodality ** 2`` as a predicted loss, and do not read agreement with a
measured training loss as validation: on Push-T this measure and the raw
training loss are both close to monotone in the dataset's mean action step
size, so they agreed for a reason that had nothing to do with ambiguity.

Against a held-out skill score, which has that scale divided out, the measure
does predict: across 48 Push-T subsets, within strata of equal subset size,
Spearman +0.39 (p = 0.006). The sign is the opposite of the mechanism above --
subsets whose neighbouring actions disagree *more* train *better* policies.
Whatever this number is doing on Push-T, it is acting as a coverage descriptor
and not as the ambiguity penalty it was built to be, so it should not be cited
as evidence that ambiguity hurts a deterministic policy.

Neighbours from the same episode are excluded: consecutive frames are nearly
identical and carry nearly identical actions, so including them would measure
the frame rate rather than the ambiguity.
"""

import numpy as np

CHUNK = 512


def neighbour_spread(embedding, actions, episode_ids, *, k=12, queries=None,
                     chunk=CHUNK):
    """Per-row dispersion of the actions at a row's nearest other-episode rows.

    Returns the spread for each queried row, and the row indices queried, so a
    caller can average over whatever grouping it cares about. Every row is a
    candidate neighbour even when only some are queried, which keeps the
    observation space shared across groups.
    """
    embedding = np.asarray(embedding, dtype=np.float64)
    actions = np.asarray(actions, dtype=np.float64)
    episode_ids = np.asarray(episode_ids)
    if queries is None:
        queries = np.arange(len(embedding))
    queries = np.asarray(queries)

    # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b, so one matmul per chunk replaces
    # a Python loop over pairs; the square root is never needed for a ranking.
    pool_square = (embedding ** 2).sum(axis=1)
    spreads = np.empty(len(queries))
    for start in range(0, len(queries), chunk):
        index = queries[start:start + chunk]
        block = embedding[index]
        distance = (pool_square[None, :] + (block ** 2).sum(axis=1)[:, None]
                    - 2.0 * block @ embedding.T)
        distance[episode_ids[None, :] == episode_ids[index][:, None]] = np.inf
        nearest = np.argpartition(distance, k - 1, axis=1)[:, :k]
        group = actions[nearest]                       # (b, k, A)
        centred = group - group.mean(axis=1, keepdims=True)
        spreads[start:start + chunk] = np.sqrt((centred ** 2).sum(axis=2).mean(axis=1))
    return spreads, queries


def action_multimodality(embedding, actions, episode_ids, *, k=12,
                         sample=4000, seed=0) -> float:
    """Mean dispersion of actions among observation-space neighbours.

    ``embedding`` is any (N, D) observation encoding, ``actions`` the matching
    (N, A) array, ``episode_ids`` the (N,) episode each row came from. Rows are
    subsampled to ``sample`` queries because the neighbour search is quadratic;
    the estimate is a mean, so subsampling costs precision, not correctness.
    """
    embedding = np.asarray(embedding, dtype=np.float64)
    rng = np.random.default_rng(seed)
    queries = None
    if len(embedding) > sample:
        queries = rng.choice(len(embedding), sample, replace=False)
    spreads, _ = neighbour_spread(embedding, actions, episode_ids, k=k, queries=queries)
    return float(spreads.mean()) if len(spreads) else float("nan")
