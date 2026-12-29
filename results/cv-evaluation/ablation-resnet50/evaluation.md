# Pooled cross-validation results

222 images, 169 patients, 2000 patient-level bootstrap resamples, 95% CI in brackets.

| Metric | neu | alt | neu − alt |
|---|---|---|---|
| default_accuracy | 0.896 [0.848, 0.940] | 0.874 [0.823, 0.922] | +0.023 [-0.019, +0.061] |
| default_sensitivity | 0.847 [0.760, 0.921] | 0.775 [0.680, 0.860] | +0.072 [+0.000, +0.144] |
| default_specificity | 0.946 [0.901, 0.983] | 0.973 [0.939, 1.000] | -0.027 [-0.063, +0.000] |
| default_precision | 0.940 [0.884, 0.983] | 0.966 [0.923, 1.000] | -0.026 [-0.066, +0.002] |
| default_f1 | 0.891 [0.832, 0.937] | 0.860 [0.795, 0.912] | +0.031 [-0.018, +0.079] |
| auc | 0.974 [0.953, 0.989] | 0.963 [0.925, 0.988] | +0.012 [-0.015, +0.048] |
| auc_within_fold | 0.980 [0.951, 0.997] | 0.965 [0.925, 0.992] | +0.015 [-0.017, +0.054] |
| average_precision | 0.974 [0.948, 0.990] | 0.969 [0.936, 0.989] | +0.005 [-0.017, +0.029] |
| val_spec90_sensitivity | 0.928 [0.871, 0.976] | 0.919 [0.846, 0.975] | +0.009 [-0.043, +0.064] |
| val_spec90_specificity | 0.910 [0.852, 0.961] | 0.910 [0.853, 0.963] | +0.000 [-0.057, +0.054] |
| val_spec95_sensitivity | 0.919 [0.860, 0.971] | 0.829 [0.734, 0.911] | +0.090 [+0.018, +0.173] |
| val_spec95_specificity | 0.928 [0.874, 0.973] | 0.955 [0.913, 0.991] | -0.027 [-0.076, +0.018] |
| val_sens90_sensitivity | 0.766 [0.660, 0.855] | 0.775 [0.680, 0.860] | -0.009 [-0.089, +0.068] |
| val_sens90_specificity | 0.964 [0.925, 0.992] | 0.973 [0.939, 1.000] | -0.009 [-0.049, +0.028] |
| val_sens95_sensitivity | 0.829 [0.731, 0.912] | 0.919 [0.846, 0.974] | -0.090 [-0.177, -0.016] |
| val_sens95_specificity | 0.946 [0.901, 0.983] | 0.901 [0.841, 0.956] | +0.045 [-0.009, +0.097] |
| roc_sensitivity_at_spec90 | 0.937 [0.836, 0.981] | 0.928 [0.839, 0.989] | +0.009 [-0.087, +0.085] |
| roc_specificity_at_sens90 | 0.937 [0.832, 0.981] | 0.937 [0.830, 0.982] | +0.000 [-0.071, +0.101] |
| roc_sensitivity_at_spec95 | 0.784 [0.651, 0.965] | 0.865 [0.688, 0.956] | -0.081 [-0.198, +0.123] |
| roc_specificity_at_sens95 | 0.856 [0.747, 0.965] | 0.865 [0.270, 0.955] | -0.009 [-0.130, +0.590] |
| brier_raw | 0.084 [0.047, 0.123] | 0.102 [0.063, 0.146] | -0.019 [-0.054, +0.016] |
| brier_calibrated | 0.079 [0.046, 0.116] | 0.089 [0.058, 0.123] | -0.010 [-0.038, +0.020] |
| uncertainty_error_auroc | 0.886 [0.835, 0.930] | 0.830 [0.706, 0.925] | +0.055 [-0.038, +0.171] |
| aurc | 0.019 [0.008, 0.034] | 0.042 [0.013, 0.086] | -0.023 [-0.063, +0.003] |

`default_*`: class as output by the model. `val_*`: threshold set on validation data. `roc_*`: read off the test ROC curve, descriptive only.

## neu

```json
{
  "scores": {
    "score_used": "margin",
    "validation_auc": {
      "margin": 0.9879068257446636
    },
    "test_auc": {
      "margin": 0.9744338933528123
    },
    "test_auc_softmax_column": 0.9744338933528123,
    "softmax_exactly_0_or_1": 8,
    "softmax_distinct_values": 207,
    "errors": 23,
    "temperature_per_fold": [
      1.4622337648859904,
      1.444385679185167,
      1.4441304786479803,
      1.4683201740627585,
      1.0595091113155468,
      1.4881281001379907,
      1.5349612786215783,
      1.427015038511111,
      1.536220747656235,
      1.4507581827429432
    ]
  },
  "without_images_of_training_patients": {
    "images_removed": 0,
    "default_accuracy": 0.8963963963963963,
    "default_sensitivity": 0.8468468468468469,
    "default_specificity": 0.9459459459459459,
    "auc": 0.9744338933528123
  }
}
```

## alt

```json
{
  "scores": {
    "score_used": "margin",
    "validation_auc": {
      "margin": 0.9742715688661635
    },
    "test_auc": {
      "margin": 0.9628276925574223
    },
    "test_auc_softmax_column": 0.9628276925574223,
    "softmax_exactly_0_or_1": 3,
    "softmax_distinct_values": 217,
    "errors": 28,
    "temperature_per_fold": [
      2.4182611574935957,
      2.458555240134946,
      2.260310079688798,
      2.264981400947205,
      2.3676372002145056,
      2.063988810782892,
      2.4339318304142004,
      2.162124337611137,
      2.4491668870859837,
      2.4220537945956373
    ]
  },
  "without_images_of_training_patients": {
    "images_removed": 1,
    "default_accuracy": 0.8733031674208145,
    "default_sensitivity": 0.7727272727272727,
    "default_specificity": 0.972972972972973,
    "auc": 0.9627354627354627
  }
}
```
