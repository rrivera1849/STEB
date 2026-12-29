# Clustering

Evaluates how well embeddings form clusters that align with style-based class labels. Episodes are embedded and K-Means clustering is applied. Quality is measured using [V-measure](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.v_measure_score.html).

## Metrics

**V-measure** is the harmonic mean of homogeneity and completeness (higher is better).
K-Means depends on its random start, so it runs once for each of 50 fixed seeds (42 to 91) on the same embeddings.

| Field in `metrics.json` | Meaning |
|---|---|
| `v_measure_mean` | Mean over the 50 seeds. **This is the official score**, used by the v1.1 boards. |
| `v_measure_per_seed` | The 50 V-measures, for seeds 42 to 91 in order. |
| `v_measure` | V-measure with the first seed, 42. The v1 and paper boards score this one. |
| `v_measure_std` | Population standard deviation over the 50 seeds. A high value means that `v_measure` depends on the seed. |

The scores are deterministic: the same embeddings give the same values.
`steb score` and `steb submit` keep all four fields, and check that they agree.
Results made before STEB 1.1.0 lack the scores per seed, so they do not count on the v1.1 boards. Run them again with `--force-rerun`.

## CLI

```bash
steb clustering rrivera1849/LUAR-MUD --dataset corpus-of-diverse-styles -e 5
```

## Datasets

List available datasets:

```bash
steb clustering --list-datasets
```
