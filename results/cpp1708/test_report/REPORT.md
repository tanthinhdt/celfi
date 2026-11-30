# CPP1708 four-descriptor CePFi test comparison

Previously scored CPP1708 published test. Threshold frozen on grouped development OOF predictions. Negative provenance unspecified.

Seed 11 was fitted on 1,607 development records for 1 epoch(s). Mean held-out-fold AUROC was 0.8446. The development-selected threshold was 0.43.

The full test has 174 records (78 positive, 96 negative). The 156-record subset removes exact historical CPPLocPred development overlap (60 positive, 96 negative).

| Model | Source | Threshold | Full AUROC | Full MCC | Full MCC at 0.5 | Subset AUROC | Subset MCC | Subset MCC at 0.5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CePFi four descriptors | current CePFi refit | 0.43 | 0.9135 | 0.7125 | 0.7220 | 0.9069 | 0.7133 | 0.7216 |
| post_cnn3_film | prior CePFi refit | 0.52 | 0.9101 | 0.7143 | 0.6934 | 0.9014 | 0.7020 | 0.6798 |
| post_cnn3_film__peptideclm | prior CePFi refit | 0.54 | 0.8850 | 0.6545 | 0.6545 | 0.8701 | 0.6429 | 0.6429 |
| cpplocpred_refit | published architecture refit | 0.52 | 0.8985 | 0.6387 | 0.6627 | 0.8874 | 0.6187 | 0.6503 |
| mlcpp_refit | published architecture refit | 0.43 | 0.8982 | 0.6095 | 0.6050 | 0.8891 | 0.5899 | 0.5846 |
| mlcpp2_refit | published architecture refit | 0.61 | 0.8718 | 0.6275 | 0.6307 | 0.8656 | 0.6234 | 0.6184 |
| perseucpp_refit | published architecture refit | 0.42 | 0.8902 | 0.5569 | 0.5696 | 0.8837 | 0.5498 | 0.5577 |
| plm4cpps_refit | published architecture refit | 0.52 | 0.9022 | 0.6595 | 0.6595 | 0.8958 | 0.6487 | 0.6487 |
| siamesecpp_refit | published architecture refit | 0.37 | 0.8737 | 0.5963 | 0.5987 | 0.8651 | 0.5739 | 0.5694 |
| kelm_cpppred_refit | published architecture refit | 0.39 | 0.8683 | 0.5569 | 0.5720 | 0.8503 | 0.5333 | 0.5345 |
| kelm_cpppred_refit_motifs_refitted | published architecture refit | 0.46 | 0.8805 | 0.6324 | 0.6050 | 0.8649 | 0.6071 | 0.5696 |
| composition_floor | reference floor | 0.48 | 0.8510 | 0.5222 | 0.5216 | 0.8536 | 0.5460 | 0.5346 |
| charge_floor | reference floor | 0.59 | 0.7647 | 0.4061 | 0.3669 | 0.7474 | 0.3327 | 0.2882 |
| cepfi_v3 | prior CePFi refit | 0.54 | 0.9201 | 0.6754 | 0.7673 | 0.9130 | 0.6711 | 0.7562 |
| graphcpp_refit | published architecture refit | 0.43 | 0.8654 | 0.6095 | 0.6199 | 0.8627 | 0.6061 | 0.6224 |
| practicpp_refit | published architecture refit | 0.46 | 0.8948 | 0.6627 | 0.6576 | 0.8892 | 0.6475 | 0.6533 |
| protbert_esm2_fusion_reconstruction | local reconstruction | 0.35 | 0.8487 | 0.5189 | 0.5488 | 0.8184 | 0.4632 | 0.4925 |

## Seed robustness

All refits use the seed-11 development duration and threshold.

| Seed | Full AUROC | Full MCC | Subset AUROC | Subset MCC |
| ---: | ---: | ---: | ---: | ---: |
| 22 | 0.9168 | 0.7018 | 0.9108 | 0.6868 |
| 33 | 0.9319 | 0.6631 | 0.9262 | 0.6434 |
| 44 | 0.9173 | 0.5799 | 0.9149 | 0.5703 |
| 55 | 0.8977 | 0.4485 | 0.8939 | 0.4179 |

## Paired differences

Differences are four-descriptor CePFi minus the named comparator. Percentile 95% intervals use whole sequence groups and condition on the fixed refits.

| Target | Comparator | ΔAUROC [95% interval] | ΔMCC [95% interval] |
| --- | --- | ---: | ---: |
| full | post_cnn3_film | +0.0033 [-0.0043, +0.0118] | -0.0018 [-0.0367, +0.0310] |
| full | cpplocpred_refit | +0.0150 [-0.0131, +0.0445] | +0.0737 [-0.0414, +0.1904] |
| full | mlcpp_refit | +0.0152 [-0.0124, +0.0446] | +0.1029 [-0.0124, +0.2176] |
| full | mlcpp2_refit | +0.0417 [+0.0051, +0.0807] | +0.0850 [-0.0105, +0.1841] |
| full | perseucpp_refit | +0.0232 [-0.0068, +0.0554] | +0.1556 [+0.0491, +0.2660] |
| full | plm4cpps_refit | +0.0113 [-0.0224, +0.0454] | +0.0530 [-0.0408, +0.1462] |
| full | siamesecpp_refit | +0.0398 [+0.0009, +0.0818] | +0.1161 [+0.0098, +0.2229] |
| full | kelm_cpppred_refit | +0.0451 [+0.0135, +0.0807] | +0.1556 [+0.0476, +0.2650] |
| full | kelm_cpppred_refit_motifs_refitted | +0.0330 [+0.0038, +0.0649] | +0.0801 [-0.0225, +0.1841] |
| full | composition_floor | +0.0625 [+0.0252, +0.1045] | +0.1902 [+0.0727, +0.3123] |
| full | charge_floor | +0.1488 [+0.0836, +0.2180] | +0.3063 [+0.1686, +0.4432] |
| full | cepfi_v3 | -0.0067 [-0.0167, +0.0024] | +0.0371 [-0.0463, +0.1202] |
| full | graphcpp_refit | +0.0481 [+0.0086, +0.0905] | +0.1029 [-0.0116, +0.2161] |
| full | practicpp_refit | +0.0187 [-0.0216, +0.0612] | +0.0498 [-0.0603, +0.1630] |
| full | protbert_esm2_fusion_reconstruction | +0.0648 [+0.0171, +0.1183] | +0.1936 [+0.0741, +0.3159] |
| historical_overlap_excluded | post_cnn3_film | +0.0056 [-0.0036, +0.0156] | +0.0113 [+0.0000, +0.0364] |
| historical_overlap_excluded | cpplocpred_refit | +0.0195 [-0.0107, +0.0516] | +0.0947 [-0.0311, +0.2226] |
| historical_overlap_excluded | mlcpp_refit | +0.0179 [-0.0121, +0.0506] | +0.1234 [+0.0047, +0.2445] |
| historical_overlap_excluded | mlcpp2_refit | +0.0413 [+0.0010, +0.0843] | +0.0899 [-0.0073, +0.1913] |
| historical_overlap_excluded | perseucpp_refit | +0.0233 [-0.0081, +0.0568] | +0.1636 [+0.0541, +0.2782] |
| historical_overlap_excluded | plm4cpps_refit | +0.0111 [-0.0255, +0.0484] | +0.0646 [-0.0346, +0.1635] |
| historical_overlap_excluded | siamesecpp_refit | +0.0418 [+0.0005, +0.0864] | +0.1395 [+0.0348, +0.2471] |
| historical_overlap_excluded | kelm_cpppred_refit | +0.0566 [+0.0239, +0.0945] | +0.1800 [+0.0749, +0.2902] |
| historical_overlap_excluded | kelm_cpppred_refit_motifs_refitted | +0.0420 [+0.0117, +0.0762] | +0.1063 [+0.0038, +0.2131] |
| historical_overlap_excluded | composition_floor | +0.0533 [+0.0185, +0.0911] | +0.1673 [+0.0411, +0.2966] |
| historical_overlap_excluded | charge_floor | +0.1595 [+0.0908, +0.2335] | +0.3806 [+0.2248, +0.5392] |
| historical_overlap_excluded | cepfi_v3 | -0.0061 [-0.0172, +0.0043] | +0.0423 [-0.0494, +0.1369] |
| historical_overlap_excluded | graphcpp_refit | +0.0443 [+0.0022, +0.0911] | +0.1072 [-0.0097, +0.2264] |
| historical_overlap_excluded | practicpp_refit | +0.0177 [-0.0272, +0.0655] | +0.0658 [-0.0583, +0.1944] |
| historical_overlap_excluded | protbert_esm2_fusion_reconstruction | +0.0885 [+0.0339, +0.1488] | +0.2501 [+0.1213, +0.3836] |
