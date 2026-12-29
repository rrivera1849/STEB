# Clustering

Evaluates how well embeddings form clusters that align with style-based class labels. Episodes are embedded and K-Means clustering is applied. Quality is measured using [V-measure](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.v_measure_score.html).

## Metrics

**V-measure** is the harmonic mean of homogeneity and completeness (higher is better).
K-Means depends on its random start, so it runs once for each of 50 fixed seeds (42 to 91) on the same embeddings.

| Field in `metrics.json` | Meaning |
|---|---|
| `v_measure` | V-measure with the first seed, 42. The v1 boards score this one. |
| `v_measure_mean` | Mean over the 50 seeds. |
| `v_measure_std` | Population standard deviation over the 50 seeds. A high value means that `v_measure` depends on the seed. |

The scores are deterministic: the same embeddings give the same values.
`steb score` and `steb submit` keep all three fields, and accept results without the last two.
Results made before STEB had the last two only have `v_measure`. Run them again with `--force-rerun` to add the others.

## CLI

```bash
steb clustering rrivera1849/LUAR-MUD --dataset corpus-of-diverse-styles -e 5
```

## Datasets

List available datasets:

```bash
steb clustering --list-datasets
```
