# Step 3: explanations and theft types

## Risk bands

Bands are set on the validation split: **High** at the best-F1 threshold (probability 0.62),
**Medium** where the model catches about 60% of thieves (probability 0.50).

| Band | Test customers | Real thieves among them | Hit rate |
|---|---|---|---|
| High | 730 | 178 | 24% |
| Medium | 933 | 117 | 13% |
| Low | 4610 | 225 | 5% |

## What the model looks at

![importance](figures/shap_importance.png)

**Watch-out:** average daily use is the strongest signal. In SGCC, confirmed thieves tend to be larger
consumers than honest ones, so the model has learned "bigger connection = riskier". That is a pattern in
this dataset, not proof of theft, and it could unfairly target large households. Step 4 adds the
energy-balance check, which is independent of size. Step 6 tested a size-neutral model (see FEEDBACK.md):
it halves false alarms among the largest homes on real data, and the dashboard's live model now leaves size out.

## Example alerts (top of the real test list)

Each reason comes from the features that pushed this customer's score up most (TreeSHAP), compared with a
typical honest customer.

**Customer 5BE3C9C0...**: theft risk **High** (95%), actually a thief: yes
- Large consumer: 223 units/day vs typical 5.5. Large connections have a higher theft rate in the data.
- Readings were stuck at nearly the same value on 23% of days (typical: 6%).
- Compared with neighbours, use swung up by 77% by the end of the year, an unusual pattern.

**Customer 22A8A6FB...**: theft risk **High** (95%), actually a thief: yes
- Large consumer: 370 units/day vs typical 5.5. Large connections have a higher theft rate in the data.
- Readings were stuck at nearly the same value on 24% of days (typical: 6%).
- Use does not follow the neighbourhood pattern (match 0.04 vs typical 0.24).

**Customer 97C907CA...**: theft risk **High** (94%), actually a thief: yes
- Large consumer: 178 units/day vs typical 5.5. Large connections have a higher theft rate in the data.
- Readings were stuck at nearly the same value on 26% of days (typical: 6%).
- The meter read zero on 20% of days (typical: 0%).

A false alarm, for honesty:

**Customer 6FD14172...**: theft risk **High** (93%), actually a thief: no
- Large consumer: 45 units/day vs typical 5.5. Large connections have a higher theft rate in the data.
- Use does not follow the neighbourhood pattern (match 0.13 vs typical 0.24).
- The meter read zero on 28% of days (typical: 0%).

## Theft type classifier

Trained only on synthetic thieves (real SGCC labels do not say how theft was done), so on real data the
type is shown as "looks like ...", not as a fact.

Macro F1 on the synthetic test set: **0.60**.

![confusion](figures/type_confusion.png)

| Type | Precision | Recall |
|---|---|---|
| gradual_decline | 0.45 | 0.43 |
| intermittent_zero | 0.78 | 0.88 |
| mean_scaled | 0.64 | 0.65 |
| peak_cap | 0.74 | 0.75 |
| random_scale | 0.50 | 0.47 |
| scale | 0.50 | 0.47 |

Pairs confused 15% of the time or more: gradual_decline as random_scale (20%), gradual_decline as scale (17%), random_scale as mean_scaled (19%), scale as gradual_decline (19%)

These confusions make sense: a steady cut and a slow decline look alike over a year, and a random daily cut
looks like a flattened random profile. So the dashboard shows **four groups** instead of six types:

| Group | Types | Correctly identified |
|---|---|---|
| bypass (zero blocks) | intermittent_zero | 88% |
| capped readings | peak_cap | 75% |
| noisy reduction | random_scale, mean_scaled | 72% |
| steady reduction | scale, gradual_decline | 63% |

Macro F1 with the four groups: **0.74**.
