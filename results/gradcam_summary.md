# Grad-CAM results (mean ± std over seeds)

share = % of the Grad-CAM map inside the object mask; area = % of the image the object covers;
share − area > 0 means the model looks at the object more than chance.

## Test images: background

| model    | aug         |   seeds | accuracy   | share on object   | object area   | share − area   | share (correct)   | share (wrong)   | sanity |ρ|   |
|:---------|:------------|--------:|:-----------|:------------------|:--------------|:---------------|:------------------|:----------------|:-------------|
| resnet18 | none        |       3 | 55.1 ± 2.0 | 40.8 ± 0.5        | 33.5 ± 0.0    | 7.3 ± 0.5      | 46.2 ± 0.4        | 34.1 ± 1.1      | 0.28 ± 0.01  |
| resnet18 | standard    |       3 | 54.4 ± 1.2 | 40.3 ± 0.7        | 33.5 ± 0.0    | 6.8 ± 0.7      | 46.1 ± 1.7        | 33.4 ± 1.3      | 0.29 ± 0.01  |
| resnet18 | photometric |       3 | 53.8 ± 0.7 | 41.6 ± 0.3        | 33.5 ± 0.0    | 8.1 ± 0.3      | 46.2 ± 0.4        | 36.3 ± 0.2      | 0.28 ± 0.02  |
| resnet18 | geometric   |       3 | 55.9 ± 1.4 | 41.8 ± 0.6        | 33.5 ± 0.0    | 8.3 ± 0.6      | 46.5 ± 0.6        | 35.7 ± 0.8      | 0.28 ± 0.00  |
| resnet18 | background  |       3 | 80.7 ± 0.4 | 50.7 ± 0.3        | 33.5 ± 0.0    | 17.2 ± 0.3     | 51.4 ± 0.1        | 47.6 ± 1.4      | 0.29 ± 0.00  |
| resnet18 | combined    |       3 | 80.1 ± 2.8 | 50.4 ± 0.6        | 33.5 ± 0.0    | 16.9 ± 0.6     | 51.3 ± 0.6        | 47.0 ± 1.7      | 0.28 ± 0.00  |

## Test images: clean

| model    | aug         |   seeds | accuracy   | share on object   | object area   | share − area   | share (correct)   | share (wrong)   | sanity |ρ|   |
|:---------|:------------|--------:|:-----------|:------------------|:--------------|:---------------|:------------------|:----------------|:-------------|
| resnet18 | none        |       3 | 91.5 ± 1.2 | 44.4 ± 0.8        | 33.5 ± 0.0    | 10.9 ± 0.8     | 44.4 ± 0.6        | 44.0 ± 2.7      | 0.27 ± 0.00  |
| resnet18 | standard    |       3 | 91.8 ± 0.3 | 44.8 ± 0.6        | 33.5 ± 0.0    | 11.3 ± 0.6     | 44.9 ± 0.6        | 43.8 ± 1.7      | 0.26 ± 0.00  |
| resnet18 | photometric |       3 | 89.7 ± 0.3 | 45.2 ± 0.7        | 33.5 ± 0.0    | 11.7 ± 0.7     | 45.4 ± 0.8        | 43.5 ± 2.0      | 0.27 ± 0.01  |
| resnet18 | geometric   |       3 | 91.6 ± 0.2 | 44.9 ± 0.4        | 33.5 ± 0.0    | 11.5 ± 0.4     | 44.9 ± 0.4        | 45.3 ± 1.4      | 0.28 ± 0.01  |
| resnet18 | background  |       3 | 89.3 ± 1.5 | 48.3 ± 0.9        | 33.5 ± 0.0    | 14.8 ± 0.9     | 48.0 ± 0.7        | 50.0 ± 2.3      | 0.30 ± 0.01  |
| resnet18 | combined    |       3 | 89.0 ± 0.5 | 49.0 ± 0.4        | 33.5 ± 0.0    | 15.5 ± 0.4     | 49.2 ± 0.5        | 47.5 ± 1.4      | 0.28 ± 0.01  |

## Randomization sanity check

36 of 36 runs passed (mean |Spearman ρ| between trained and random-weight maps below 0.5).
