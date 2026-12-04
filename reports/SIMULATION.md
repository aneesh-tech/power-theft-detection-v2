# Step 4: simulated area, energy balance and fusion

**Simulated:** Marathahalli, Bengaluru (simulated grid). 4 transformers x 3 line segments x
10 houses = 120 houses, replayed over 364 days from 2025-11-03.
Positions and network are simulated; consumption is real SGCC data from honest test customers, with theft and
occasions injected. Technical line loss is 3%-8% per segment with daily noise.

## Planted scenarios and whether they were caught

| Scenario | Where | Days | Energy-balance check | ML model | Caught | Days to detect |
|---|---|---|---|---|---|---|
| hidden_hook | TF4-S1 | 106 | sustained_leak | n/a (no meter change) | yes | 0 |
| hidden_hook | TF1-S1 | 46 | sustained_leak | n/a (no meter change) | yes | 0 |
| event_hook | TF3-S1 | 1 | short_leak | n/a (no meter change) | yes | 0 |
| event_hook | TF2-S3 | 3 | short_leak | n/a (no meter change) | yes | 0 |
| event_hook | TF3-S3 | 3 | short_leak | n/a (no meter change) | yes | 0 |
| meter_tamper (gradual_decline) | TF1-S1-H09 | 162 | sustained_leak | flagged | yes | 85 |
| meter_tamper (scale) | TF1-S2-H03 | 152 | sustained_leak | not flagged | yes | 110 |
| meter_tamper (random_scale) | TF1-S2-H04 | 149 | sustained_leak | flagged | yes | 0 |
| meter_tamper (gradual_decline) | TF1-S2-H10 | 256 | sustained_leak | flagged | yes | 171 |
| meter_tamper (gradual_decline) | TF1-S3-H09 | 103 | missed | not flagged | no | - |
| meter_tamper (scale) | TF2-S1-H02 | 130 | sustained_leak | flagged | yes | 0 |
| meter_tamper (scale) | TF2-S1-H09 | 136 | missed | flagged | yes | - |
| meter_tamper (gradual_decline) | TF4-S2-H07 | 100 | sustained_leak | flagged | yes | 0 |
| meter_tamper (mean_scaled) | TF4-S2-H08 | 135 | sustained_leak | not flagged | yes | 0 |
| meter_tamper (random_scale) | TF4-S3-H09 | 296 | short_leak, sustained_leak | flagged | yes | 1 |

Summary: event_hook 3/3, hidden_hook 2/2, meter_tamper 9/10

## Occasions that must NOT raise theft alerts

- Festival days planted: 6 (everyone uses 15-35% more). Party days planted: 162.
- Leak alarms that match no real theft (false leak alarms): **0** across 12 segments x 364 days.
- ML model flags: 12% of honest party houses (26), 10% of honest
  vacation houses (21), 9% of honest houses with no event (66).

Parties and festivals never open a gap in the energy balance, because the extra energy goes through the meter.

**Honest notes**
- A slow, gradual tamper takes months to show up on the line, because it starts with a tiny cut. The ML
  model catches most of these earlier from the house's own pattern; together they miss 1 of 10 here.
- Zero false leak alarms is partly because the simulated line loss is well behaved. Real feeders have
  meter timing errors and seasonal loss changes, so the threshold (k = 4 MADs) should be re-tuned on real data.
- Detection is daily. With 15-minute data (or ESP32 hardware later) hooks would be caught within hours.

![hidden hook](figures/sim_hidden_hook.png)

## Fusion (rule-based v1)

A house's final score is its ML probability, raised by 35% of the remaining gap if its segment has a sustained
leak. Inside a leaking segment, houses are ranked by ML score so the inspector knows where to start. If no house
in a leaking segment stands out, the likely cause is an unmetered hook on the line itself.

Top 10 houses after fusion:

| House | Segment | ML probability | Segment leaking | Final score | Truth |
|---|---|---|---|---|---|
| TF1-S2-H10 | TF1-S2 | 0.88 | yes | 0.92 | meter_tamper |
| TF1-S1-H09 | TF1-S1 | 0.85 | yes | 0.90 | meter_tamper |
| TF4-S2-H07 | TF4-S2 | 0.79 | yes | 0.86 | meter_tamper |
| TF2-S1-H02 | TF2-S1 | 0.78 | yes | 0.86 | meter_tamper |
| TF4-S3-H02 | TF4-S3 | 0.77 | yes | 0.85 | honest |
| TF4-S2-H01 | TF4-S2 | 0.75 | yes | 0.84 | honest |
| TF4-S3-H09 | TF4-S3 | 0.72 | yes | 0.82 | meter_tamper |
| TF4-S1-H10 | TF4-S1 | 0.71 | yes | 0.81 | honest |
| TF2-S1-H09 | TF2-S1 | 0.71 | yes | 0.81 | meter_tamper |
| TF1-S2-H04 | TF1-S2 | 0.68 | yes | 0.79 | meter_tamper |


## Live replay (what the dashboard actually raises)

The backend replays the year day by day. The live model scores each house weekly on the data seen so far
(it was trained on partial histories, see `scripts/12_train_live_model.py`), and a house alert needs
persistence: very sure for 4 weeks in a row, or among the 2 most suspicious houses on a leaking line for 2 weeks.

| Alert type | Count |
|---|---|
| house_theft | 24 |
| segment_leak | 6 |
| short_leak | 6 |

- House theft alerts: **7 of 10** tampering houses caught,
  plus 17 honest houses sent for inspection (about 71%
  of house alerts are false alarms, against a base rate of 8% thieves).
- Line leak alerts (High): TF4-S3 on 2025-12-03, TF4-S1 on 2026-02-02, TF1-S1 on 2026-04-23, TF1-S2 on 2026-05-09, TF2-S1 on 2026-05-21, TF4-S2 on 2026-06-20. 6 of 6 are on lines with real theft.
- Short-term leak digests (Low): TF4-S3 on 2025-11-17, TF4-S3 on 2025-11-24, TF2-S3 on 2026-01-13, TF3-S1 on 2026-04-01, TF4-S3 on 2026-07-01, TF3-S3 on 2026-10-24.
