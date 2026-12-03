# Results summary

Test images: 200 (100 melanoma). Best CNN (validation AUC): CNN-2 (EfficientNet-B0).

## Main results

   Arm            Model Sensitivity, % (95% CI) Specificity, % (95% CI) Accuracy, %    F1        AUC (95% CI) TP/FN/TN/FP  Invalid answers
 CNN-1         ResNet50        53.0 (43.0–63.0)       97.0 (93.0–100.0)        75.0 0.679 0.882 (0.834–0.924)  53/47/97/3                0
 CNN-2  EfficientNet-B0        86.0 (79.0–92.0)        61.0 (52.0–71.0)        73.5 0.764 0.847 (0.789–0.894) 86/14/61/39                0
LLM-1a GPT-4o zero-shot        79.0 (71.0–87.0)        47.0 (37.0–57.0)        63.0 0.681 0.694 (0.626–0.763) 79/21/47/53                0
LLM-1b  GPT-4o few-shot        61.0 (52.0–71.0)        49.0 (39.0–59.0)        55.0 0.575 0.570 (0.490–0.647) 61/39/49/51               10
LLM-2a Claude zero-shot        88.0 (81.0–94.0)        66.0 (56.0–75.0)        77.0 0.793 0.791 (0.722–0.852) 88/12/66/34                0
LLM-2b  Claude few-shot        87.0 (80.0–93.0)        53.0 (43.0–62.0)        70.0 0.744 0.763 (0.689–0.831) 87/13/53/47                0

## Paired comparisons

      Comparison                      Family Δ sens., pp p sens. p sens. adj. Δ spec., pp p spec. p spec. adj.            Δ AUC (95% CI)  p AUC p AUC adj. Comparable (plan: |Δ|<0.05 and CI incl. 0) Non-inferior (lower CI > −0.05)
 LLM-1a vs CNN-2             LLM vs best CNN        -7.0   0.248        1.000       -14.0   0.059        0.357 -0.154 (-0.236 to -0.071) <0.001      0.002                                         no                              no
 LLM-1b vs CNN-2             LLM vs best CNN       -25.0  <0.001       <0.001       -12.0   0.081        0.484 -0.277 (-0.363 to -0.192) <0.001     <0.001                                         no                              no
 LLM-2a vs CNN-2             LLM vs best CNN        +2.0   0.815        1.000        +5.0   0.487        1.000 -0.056 (-0.125 to +0.013)  0.110      0.660                                         no                              no
 LLM-2b vs CNN-2             LLM vs best CNN        +1.0   1.000        1.000        -8.0   0.291        1.000 -0.084 (-0.158 to -0.009)  0.028      0.165                                         no                              no
LLM-1b vs LLM-1a Few-shot vs zero-shot (SQ1)       -18.0  <0.001        0.003        +2.0   0.856        1.000 -0.124 (-0.190 to -0.057) <0.001      0.002                                                                           
LLM-2b vs LLM-2a Few-shot vs zero-shot (SQ1)        -1.0   1.000        1.000       -13.0   0.011        0.064 -0.028 (-0.073 to +0.017)  0.229      1.000                                                                           

## Test–retest (SQ2)

   Arm            Model  Images Identical in all 3 repeats, % Fleiss' κ Mean pairwise Cohen's κ
LLM-1a GPT-4o zero-shot      50                          84.0     0.758                   0.758
LLM-1b  GPT-4o few-shot      50                          86.0     0.826                   0.827
LLM-2a Claude zero-shot      50                          94.0     0.919                   0.919
LLM-2b  Claude few-shot      50                          96.0     0.942                   0.942

## Sensitivity analysis (invalid excluded)

   Arm            Model  Valid answers Sensitivity, % Specificity, %   AUC
 CNN-1         ResNet50            200           53.0           97.0 0.882
 CNN-2  EfficientNet-B0            200           86.0           61.0 0.847
LLM-1a GPT-4o zero-shot            200           79.0           47.0 0.694
LLM-1b  GPT-4o few-shot            190           64.2           51.6 0.632
LLM-2a Claude zero-shot            200           88.0           66.0 0.791
LLM-2b  Claude few-shot            200           87.0           53.0 0.763

