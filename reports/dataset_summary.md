# Dataset summary

- Raw rows: **1250**
- After cleaning + de-duplication: **1198** (52 removed)

| Split | Rows |
|---|---|
| train | 838 |
| val | 180 |
| test | 180 |

## Class counts: category

| Class | All | Train | Val | Test | % of all |
|---|---|---|---|---|---|
| Technical | 330 | 230 | 50 | 50 | 27.5% |
| Account | 278 | 195 | 41 | 42 | 23.2% |
| Billing | 243 | 170 | 37 | 36 | 20.3% |
| Shipping | 227 | 159 | 34 | 34 | 18.9% |
| General | 120 | 84 | 18 | 18 | 10.0% |

## Class counts: priority

| Class | All | Train | Val | Test | % of all |
|---|---|---|---|---|---|
| Medium | 475 | 331 | 72 | 72 | 39.6% |
| High | 372 | 261 | 55 | 56 | 31.1% |
| Low | 351 | 246 | 53 | 52 | 29.3% |

## Category x Priority

| category   |   High |   Low |   Medium |
|:-----------|-------:|------:|---------:|
| Account    |     90 |    71 |      117 |
| Billing    |     94 |    47 |      102 |
| General    |      2 |    99 |       19 |
| Shipping   |     47 |    74 |      106 |
| Technical  |    139 |    60 |      131 |
