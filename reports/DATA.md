# Step 1 data report

## SGCC dataset

Source: State Grid Corporation of China (SGCC) electricity theft dataset,
public mirror at github.com/henryRDlab/ElectricityTheftDetection.
42,372 customers, daily kWh from 2014-01-01 to 2016-10-31, label `FLAG`
(1 = confirmed thief, 3,615 customers, 8.5%).

### Cleaning decisions

| Decision | Why |
|---|---|
| Use the last **52 full weeks** (2015-11-02 .. 2016-10-30, 364 days) | 34% of customers are more than 30% empty over the full period, mostly because they have no 2014 data. Over the last year only 1.3% are. Whole weeks let the CNN use a 52 x 7 matrix. |
| Drop customers with more than **30% missing** days in the window | 41,815 kept (3,466 thieves, 8.3%). |
| Add back calendar days missing from the raw file | the raw file has 1,034 of 1,035 days. |
| Fill gaps of up to **3 days** by linear interpolation; fill longer gaps with the customer's **own median**, and record all gaps in a missing mask | 8.0% of cells missing before, 7.4% after interpolation. Filling with 0 would make data outages look like a meter reading zero, which is itself a theft signal. Late December 2015 had a data outage affecting about 43% of customers for two weeks, so this matters. |
| Cap each customer's readings at **mean + 3 std** of their own data | removes meter glitches (the raw maximum is 800,003 kWh/day). |
| **Customer-level** stratified split 70 / 15 / 15 (seed 42) | no customer is in two splits, so no leakage. |

| Split | Customers | Thieves |
|---|---|---|
| train | 29,270 | 2,426 |
| val | 6,272 | 520 |
| test | 6,273 | 520 |

**Watch-out:** thieves have more missing data (9.9% vs 7.8%). A model could
learn "missing = thief". In step 2 we will report results with and without the
missing mask as a feature.

## Synthetic theft-type dataset

Built only from honest customers, separately inside each split, so the
synthetic sets are customer-disjoint too. 30% of customers get one theft type,
applied to a random window covering at least 25% of the year, with random
strength.

| Theft type | What the meter reports | Count | Avg. energy hidden in window |
|---|---|---|---|
| scale | 20-80% of real use | 1,842 | 50% |
| intermittent_zero | 0 on random blocks of 3-14 days (bypass) | 1,798 | 53% of days |
| random_scale | a different 20-80% each day | 1,844 | 50% |
| mean_scaled | flattened profile at 20-80% of the mean | 1,851 | 50% |
| peak_cap | capped at a low percentile | 1,781 | 49% |
| gradual_decline | slides from 100% down to 20-60% | 1,779 | 30% |

Benign scenarios, label stays 0, applied to anyone including thieves:

| Scenario | Effect | Customers |
|---|---|---|
| party | x1.5-3 for 1-3 days, 1-4 times a year | 11,497 |
| vacation | x0.05-0.3 for 5-20 days (a drop that is not theft) | 5,661 |
| festival | x1.1-1.4 on holidays (off by default, the real data already has festival effects) | 0 |

Total: 38,349 customers, 10,895 thieves (train 26,844 / 7,656, val 5,752 /
1,580, test 5,753 / 1,659).

![examples](figures/injection_examples.png)

## Known limitations

- SGCC is daily only, so intraday patterns (night zeroing) cannot be learned
  from it. The London half-hourly smart meter data could not be downloaded
  from this environment. The simulator in step 4 will generate intraday shapes
  from daily totals instead, and this is stated as simulated.
- Some "honest" SGCC customers may be undetected thieves. Synthetic results
  are therefore reported separately from real-label results, and the real
  SGCC test score is the headline number.
- The holiday calendar is Chinese for SGCC. Karnataka festivals will be used
  for the simulated Bengaluru area.
