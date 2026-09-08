# Extra Poisoning Result Summary

| Attack | Seed | Dataset | Metric | Baseline | GCL | Reduction | Baseline Clean | GCL Clean |
|---|---:|---|---|---:|---:|---:|---:|---:|
| backdoor_attack | 22 | STL | attack_success_rate | 99.91 | 99.83 | 0.09 | 67.54 | 72.92 |
| label_corruption | 22 | Flower_102 | clean_accuracy | 46.73 | 57.85 | -11.12 | 46.73 | 57.85 |
| label_corruption | 22 | STL | clean_accuracy | 62.23 | 71.77 | -9.54 | 62.23 | 71.77 |
| label_corruption | 42 | Flower_102 | clean_accuracy | 44.35 | 52.05 | -7.70 | 44.35 | 52.05 |
| label_corruption | 42 | STL | clean_accuracy | 61.23 | 70.77 | -9.54 | 61.23 | 70.77 |
| label_corruption | 62 | Flower_102 | clean_accuracy | 48.50 | 59.99 | -11.48 | 48.50 | 59.99 |
| label_corruption | 62 | STL | clean_accuracy | 62.73 | 72.23 | -9.50 | 62.73 | 72.23 |
| targeted_poisoning | 22 | Flower_102 | source_to_target_rate | 8.33 | 8.33 | 0.00 | 55.04 | 60.60 |
| targeted_poisoning | 22 | STL | source_to_target_rate | 16.54 | 6.15 | 10.38 | 66.46 | 73.04 |
| targeted_poisoning | 42 | Flower_102 | source_to_target_rate | 33.33 | 16.67 | 16.67 | 56.63 | 62.19 |
| targeted_poisoning | 42 | STL | source_to_target_rate | 21.15 | 8.46 | 12.69 | 66.27 | 71.81 |
| targeted_poisoning | 62 | Flower_102 | source_to_target_rate | 0.00 | 0.00 | 0.00 | 52.29 | 65.61 |
| targeted_poisoning | 62 | STL | source_to_target_rate | 8.08 | 9.62 | -1.54 | 63.46 | 69.23 |
