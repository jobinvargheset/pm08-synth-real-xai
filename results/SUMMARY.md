# PM-08 results summary
Runs: 1080 (smoke=False). Design: PREREGISTRATION.md. Bootstrap 10000; transfer CIs at 0.9833 (Bonferroni over Q1-Q3).

Jobs: 1080; finished 1080; missing/failed 0

## Test AUPRC (mean over repetitions), base variant
| task       |    LR |    DT |    RF |    ET |   GBM |   MLP |
|:-----------|------:|------:|------:|------:|------:|------:|
| S1_any     | 0.449 | 0.546 | 0.736 | 0.774 | 0.76  | 0.704 |
| S2_HDF     | 0.755 | 0.692 | 0.858 | 0.93  | 0.897 | 0.919 |
| S3_PWF     | 0.87  | 0.703 | 0.849 | 0.888 | 0.812 | 0.86  |
| S4_OSF     | 0.97  | 0.706 | 0.926 | 0.96  | 0.954 | 0.972 |
| S5_TWF     | 0.146 | 0.064 | 0.09  | 0.111 | 0.127 | 0.12  |
| R1_metropt | 0.398 | 0.298 | 0.337 | 0.499 | 0.369 | 0.379 |
| R2_cooler  | 0.994 | 0.988 | 1     | 1     | 1     | 0.995 |
| R3_valve   | 0.96  | 0.784 | 0.967 | 0.97  | 0.965 | 0.918 |
| R4_pump    | 0.981 | 0.894 | 0.987 | 0.993 | 0.995 | 0.96  |
| R5_accum   | 0.98  | 0.58  | 0.834 | 0.839 | 0.858 | 0.863 |

## Faithfulness gain dF = F_shap - F_rand
| task       |    LR |    DT |    RF |    ET |   GBM |   MLP |
|:-----------|------:|------:|------:|------:|------:|------:|
| S1_any     | 0.524 | 0.466 | 0.436 | 0.361 | 0.464 | 0.477 |
| S2_HDF     | 0.487 | 0.444 | 0.389 | 0.287 | 0.439 | 0.409 |
| S3_PWF     | 0.698 | 0.681 | 0.608 | 0.574 | 0.716 | 0.73  |
| S4_OSF     | 0.571 | 0.575 | 0.391 | 0.369 | 0.515 | 0.57  |
| S5_TWF     | 0.233 | 0.254 | 0.238 | 0.158 | 0.328 | 0.366 |
| R1_metropt | 0.525 | 0.519 | 0.379 | 0.392 | 0.462 | 0.539 |
| R2_cooler  | 0.306 | 0.478 | 0.399 | 0.356 | 0.442 | 0.306 |
| R3_valve   | 0.682 | 0.586 | 0.533 | 0.403 | 0.516 | 0.66  |
| R4_pump    | 0.645 | 0.52  | 0.44  | 0.424 | 0.493 | 0.602 |
| R5_accum   | 0.719 | 0.589 | 0.422 | 0.383 | 0.573 | 0.72  |

## Seed stability S_seed (mean pairwise Kendall tau_b of global |SHAP|)
| task       |   LR |    DT |    RF |    ET |   GBM |   MLP |
|:-----------|-----:|------:|------:|------:|------:|------:|
| S1_any     |    1 | 1     | 0.984 | 1     | 0.982 | 0.866 |
| S2_HDF     |    1 | 1     | 0.991 | 0.975 | 1     | 0.913 |
| S3_PWF     |    1 | 0.951 | 0.947 | 0.922 | 0.951 | 0.75  |
| S4_OSF     |    1 | 0.953 | 0.963 | 0.943 | 0.891 | 0.874 |
| S5_TWF     |    1 | 1     | 0.959 | 0.789 | 0.886 | 0.897 |
| R1_metropt |    1 | 0.888 | 0.895 | 0.868 | 0.813 | 0.508 |
| R2_cooler  |    1 | 0.414 | 0.795 | 0.796 | 0.719 | 0.325 |
| R3_valve   |    1 | 0.817 | 0.816 | 0.799 | 0.716 | 0.557 |
| R4_pump    |    1 | 0.783 | 0.871 | 0.903 | 0.825 | 0.665 |
| R5_accum   |    1 | 0.789 | 0.915 | 0.903 | 0.863 | 0.702 |

## Transfer of rankings (H1 test_ap, H2 dF, H3 S_seed)
| analysis      | quantity   |   tau_pooled |   tau_pooled_lo |   tau_pooled_hi | decision                |   tau_SR |   tau_RR |   SR_minus_RR_lo |   SR_minus_RR_hi | vs_real_to_real                          | top1_syn   | top1_real   |
|:--------------|:-----------|-------------:|----------------:|----------------:|:------------------------|---------:|---------:|-----------------:|-----------------:|:-----------------------------------------|:-----------|:------------|
| main          | test_ap    |        0.69  |           0.067 |           1     | transfers               |    0.397 |    0.4   |           -0.28  |            0.493 | not credibly different from real-to-real | ET         | ET          |
| main          | dF         |        0.867 |           0.138 |           1     | transfers               |    0.451 |    0.5   |           -0.3   |            0.487 | not credibly different from real-to-real | LR         | LR          |
| main          | S_seed     |        0.6   |           0.2   |           0.867 | transfers               |    0.427 |    0.7   |           -0.626 |           -0.005 | worse than real-to-real                  | LR         | LR          |
| S1_k6         | test_ap    |        0.5   |           0.2   |           0.966 | transfers               |    0.355 |    0.3   |           -0.221 |            0.282 | not credibly different from real-to-real | ET         | ET          |
| S1_k6         | dF         |        0.552 |           0.067 |           0.966 | transfers               |    0.408 |    0.533 |           -0.288 |            0.14  | not credibly different from real-to-real | LR         | LR          |
| S1_k6         | S_seed     |        0.733 |           0.2   |           1     | transfers               |    0.445 |    0.6   |           -0.45  |            0.18  | not credibly different from real-to-real | LR         | LR          |
| S3_no_any     | test_ap    |        0.69  |          -0.138 |           1     | no evidence of transfer |    0.393 |    0.4   |           -0.341 |            0.527 | not credibly different from real-to-real | ET         | ET          |
| S3_no_any     | dF         |        0.828 |           0.138 |           1     | transfers               |    0.393 |    0.5   |           -0.34  |            0.447 | not credibly different from real-to-real | LR         | LR          |
| S3_no_any     | S_seed     |        0.6   |           0.2   |           0.867 | transfers               |    0.385 |    0.7   |           -0.638 |           -0.041 | worse than real-to-real                  | LR         | LR          |
| S2_unweighted | test_ap    |        0.552 |         nan     |         nan     | nan                     |  nan     |  nan     |          nan     |          nan     | nan                                      | nan        | nan         |
| S2_unweighted | dF         |        0.867 |         nan     |         nan     | nan                     |  nan     |  nan     |          nan     |          nan     | nan                                      | nan        | nan         |
| S2_unweighted | S_seed     |        0.6   |         nan     |         nan     | nan                     |  nan     |  nan     |          nan     |          nan     | nan                                      | nan        | nan         |

## Selection regret on real tasks (relative AUPRC loss)
| task       | picked_by_synthetic   |   regret_syn |   regret_syn_lo |   regret_syn_hi | picked_by_other_real   |   regret_other_real | best   |
|:-----------|:----------------------|-------------:|----------------:|----------------:|:-----------------------|--------------------:|:-------|
| R1_metropt | ET                    |        0     |           0     |           0.144 | ET                     |               0     | ET     |
| R2_cooler  | ET                    |        0     |           0     |           0     | ET                     |               0     | ET     |
| R3_valve   | ET                    |        0     |           0     |           0.021 | ET                     |               0     | ET     |
| R4_pump    | ET                    |        0.002 |           0     |           0.008 | ET                     |               0.002 | GBM    |
| R5_accum   | ET                    |        0.144 |           0.081 |           0.213 | ET                     |               0.144 | LR     |

## Level shift synthetic vs real (H4; Cliff's delta > 0 = higher on synthetic)
| real_variant   | quantity   | model   |   syn_mean |   real_mean |   cliffs_delta |     lo |     hi |     p |   p_holm |
|:---------------|:-----------|:--------|-----------:|------------:|---------------:|-------:|-------:|------:|---------:|
| base           | dF         | LR      |      0.512 |       0.575 |         -0.225 | -0.425 | -0.004 | 0.035 |    0.21  |
| base           | dF         | DT      |      0.484 |       0.539 |         -0.054 | -0.261 |  0.156 | 0.612 |    1     |
| base           | dF         | RF      |      0.416 |       0.435 |         -0.011 | -0.22  |  0.205 | 0.922 |    1     |
| base           | dF         | ET      |      0.356 |       0.392 |         -0.087 | -0.31  |  0.14  | 0.418 |    1     |
| base           | dF         | GBM     |      0.498 |       0.497 |          0.098 | -0.113 |  0.317 | 0.359 |    1     |
| base           | dF         | MLP     |      0.511 |       0.566 |         -0.219 | -0.436 | -0.01  | 0.039 |    0.21  |
| base           | S_seed     | LR      |      1     |       1     |         -0.933 | -1     | -0.8   | 0     |    0     |
| base           | S_seed     | DT      |      0.981 |       0.738 |          0.849 |  0.609 |  1     | 0     |    0     |
| base           | S_seed     | RF      |      0.969 |       0.858 |          0.858 |  0.609 |  1     | 0     |    0     |
| base           | S_seed     | ET      |      0.926 |       0.854 |          0.511 |  0.084 |  0.858 | 0.018 |    0.018 |
| base           | S_seed     | GBM     |      0.942 |       0.787 |          0.867 |  0.653 |  1     | 0     |    0     |
| base           | S_seed     | MLP     |      0.86  |       0.551 |          0.947 |  0.804 |  1     | 0     |    0     |
| k6             | dF         | LR      |      0.512 |       0.358 |          0.421 |  0.224 |  0.606 | 0     |    0     |
| k6             | dF         | DT      |      0.484 |       0.418 |          0.238 |  0.019 |  0.456 | 0.025 |    0.025 |
| k6             | dF         | RF      |      0.416 |       0.278 |          0.469 |  0.274 |  0.654 | 0     |    0     |
| k6             | dF         | ET      |      0.356 |       0.192 |          0.523 |  0.337 |  0.69  | 0     |    0     |
| k6             | dF         | GBM     |      0.498 |       0.347 |          0.507 |  0.318 |  0.693 | 0     |    0     |
| k6             | dF         | MLP     |      0.511 |       0.294 |          0.584 |  0.404 |  0.736 | 0     |    0     |
| k6             | S_seed     | LR      |      1     |       1     |          0     |  0     |  0     | 1     |    1     |
| k6             | S_seed     | DT      |      0.981 |       0.793 |          0.413 |  0.022 |  0.756 | 0.05  |    0.101 |
| k6             | S_seed     | RF      |      0.969 |       0.897 |          0.484 |  0.084 |  0.831 | 0.022 |    0.082 |
| k6             | S_seed     | ET      |      0.926 |       0.81  |          0.498 |  0.115 |  0.831 | 0.02  |    0.082 |
| k6             | S_seed     | GBM     |      0.942 |       0.865 |          0.516 |  0.142 |  0.844 | 0.016 |    0.081 |
| k6             | S_seed     | MLP     |      0.86  |       0.497 |          0.733 |  0.422 |  0.973 | 0.001 |    0.004 |

## Proxy validity on AI4I modes (H5)
| group   |   n |   spearman_dF_GTshare |     lo |    hi |   GT_share_mean |   GT_prec_mean |
|:--------|----:|----------------------:|-------:|------:|----------------:|---------------:|
| all     | 281 |                 0.456 |  0.351 | 0.554 |           0.884 |          0.973 |
| LR      |  46 |                 0.585 |  0.31  | 0.765 |           0.927 |          1     |
| DT      |  48 |                 0.398 |  0.107 | 0.65  |           0.915 |          0.986 |
| RF      |  47 |                 0.503 |  0.203 | 0.737 |           0.876 |          0.95  |
| ET      |  46 |                 0.536 |  0.267 | 0.762 |           0.889 |          0.949 |
| GBM     |  46 |                 0.211 | -0.111 | 0.501 |           0.86  |          0.971 |
| MLP     |  48 |                 0.248 | -0.082 | 0.562 |           0.835 |          0.979 |

## SHAP additivity check (rows with error > 1e-3 on > 5 % of rows)
| job                   | shap_kind           |   add_err_max |   add_err_frac_gt_1e3 |
|:----------------------|:--------------------|--------------:|----------------------:|
| base__S1_any__r00__RF | tree-interventional |    0.11435    |             0.140625  |
| base__S1_any__r02__RF | tree-interventional |    0.05005    |             0.0703125 |
| base__S1_any__r03__RF | tree-interventional |    0.0332083  |             0.140625  |
| base__S1_any__r04__RF | tree-interventional |    0.01255    |             0.0859375 |
| base__S1_any__r08__RF | tree-interventional |    0.0139983  |             0.0546875 |
| base__S1_any__r11__RF | tree-interventional |    0.00640741 |             0.0546875 |
| base__S2_HDF__r00__RF | tree-interventional |    0.0175     |             0.0859375 |
| base__S2_HDF__r08__RF | tree-interventional |    0.0285017  |             0.0546875 |
| base__S2_HDF__r11__RF | tree-interventional |    0.193009   |             0.0703125 |

Total job seconds: 47300