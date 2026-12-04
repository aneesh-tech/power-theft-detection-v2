# Step 2 results: theft detection models

All thresholds were chosen on the validation split (best F1) and applied once to the test split.
Customers in the test split were never seen in training.

## Real SGCC labels (headline result)

Test set: 6,273 customers, 520 confirmed thieves (8.3%). Predicting "everyone honest" would score 91.7% accuracy,
which is why accuracy is not used.

| Model | AUC | PR-AUC | MAP@100 | Precision | Recall | F1 | False alarm rate |
|---|---|---|---|---|---|---|---|
| Isolation Forest (old project) | 0.537 | 0.098 | 0.170 | 0.096 | 0.494 | 0.160 | 0.422 |
| XGBoost + features | 0.731 | 0.278 | 0.755 | 0.244 | 0.342 | 0.285 | 0.096 |
| XGBoost + features + missing share | 0.738 | 0.293 | 0.795 | 0.298 | 0.304 | 0.301 | 0.065 |
| Wide & Deep CNN | 0.717 | 0.260 | 0.628 | 0.268 | 0.387 | 0.317 | 0.095 |
| XGBoost + CNN ensemble | 0.738 | 0.287 | 0.733 | 0.304 | 0.333 | 0.318 | 0.069 |

- The old project's approach (Isolation Forest) is close to random on real labels (AUC around 0.54). It flags anything unusual, not theft.
- XGBoost on theft-shaped features is the best single model. Of its 100 most suspicious customers, MAP@100 is around 0.75-0.8,
  meaning inspectors visiting the top of the list mostly find real thieves.
- Adding "share of missing days" as a feature helps only slightly (AUC +0.007), so the model is not relying on the
  "missing data = thief" shortcut. The main model leaves it out.
- Many published SGCC papers report higher AUC, often using all 34 months of data and different split rules, so
  numbers are not directly comparable. Here we use one year and a strict customer-level split.

## Synthetic theft types (with parties and vacations)

Test set: 5,753 customers, 1,659 with injected theft.

| Model | AUC | PR-AUC | MAP@100 | Precision | Recall | F1 | False alarm rate |
|---|---|---|---|---|---|---|---|
| Isolation Forest (old project) | 0.637 | 0.352 | 0.184 | 0.367 | 0.853 | 0.513 | 0.596 |
| XGBoost + features | 0.871 | 0.774 | 1.000 | 0.700 | 0.646 | 0.672 | 0.112 |
| Wide & Deep CNN | 0.837 | 0.723 | 1.000 | 0.609 | 0.694 | 0.649 | 0.181 |
| XGBoost + CNN ensemble | 0.877 | 0.783 | 1.000 | 0.673 | 0.705 | 0.688 | 0.139 |

### Share of each theft type caught

| Model | gradual_decline | intermittent_zero | mean_scaled | peak_cap | random_scale | scale |
|---|---|---|---|---|---|---|
| Isolation Forest (old project) | 79% | 100% | 93% | 60% | 94% | 85% |
| XGBoost + features | 47% | 83% | 73% | 64% | 62% | 59% |
| Wide & Deep CNN | 56% | 81% | 81% | 51% | 77% | 67% |
| XGBoost + CNN ensemble | 54% | 84% | 81% | 59% | 77% | 66% |

| Model | Party houses flagged | Vacation houses flagged | Houses with no event flagged |
|---|---|---|---|
| Isolation Forest (old project) | 72% | 67% | 53% |
| XGBoost + features | 13% | 13% | 10% |
| Wide & Deep CNN | 20% | 20% | 16% |
| XGBoost + CNN ensemble | 15% | 17% | 12% |

![false alarms](figures/false_alarms_by_event.png)

**Key result:** the old approach wrongly flags most houses that had a party or a vacation. The new model flags
party houses almost as rarely as houses with no event at all, because its features look for lasting drops, not spikes.
Gradual decline (slow tampering) and peak capping are the hardest theft types and the target for step 3 and the
energy-balance check in step 4.
