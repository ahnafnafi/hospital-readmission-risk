# Who will be back in hospital within 30 days?

*Personal portfolio project on public data. Not work for a client or employer.*

*Not a medical tool.*

**Short answer: the model helps a nurse choose who to call, but it cannot say who will return.** If a hospital can phone 10% of diabetic patients after discharge, the model's list contains 24% of all readmissions. Calling at random would reach 10%. A one-line rule ("most hospital stays last year") already reaches 20%.

## Results

99,343 hospital stays by 69,990 patients. Tested on patients the model had never seen.

| Method | AUC (0.5 = guessing) | Readmissions reached by calling 10% |
| --- | --- | --- |
| Rule: stays in the last year | 0.61 | 20% |
| Logistic regression | 0.67 | 23% |
| **Gradient boosting** | **0.68** | **24%** |

![Who to call first](figures/reach.png)

Gradient boosting beats logistic regression by only 0.005 to 0.014 AUC. If staff need to understand the score, logistic regression is a fair choice.

## A common shortcut that breaks the risk scores

Only 11% of patients return within 30 days, so many tutorials "balance" the classes. Tested here, the ranking stays the same, but the stated risks become nonsense: the balanced model says 47% on average when the truth is 11%.

![Stated risk against reality](figures/calibration.png)

## Is it fair?

Race and gender are not used by the model. They are kept only to check the results.

| Group | Share of its readmissions the list catches | AUC |
| --- | --- | --- |
| Women / Men | 25% / 24% | 0.68 / 0.67 |
| African American / Caucasian | 25% / 25% | 0.68 / 0.67 |
| Under 50 | 35% | 0.73 |
| 70 and over | 22% | 0.64 |

The gap is by **age**. The model is weakest for the oldest patients, who are readmitted most often. Other race groups had too few cases to judge.

## Choices worth knowing

- **Patients who died or went to hospice are removed.** They cannot be readmitted, so they do not belong on a call list. This could have changed the score, but it did not (0.675 either way).
- **No patient is in both training and test data.** A careless split could have inflated the score. It did not (0.67 against 0.68), but the safe split is still used.
- **What it cannot see:** family support, income, distance to hospital, whether medicine was taken.

## Limits

US hospitals, 1999 to 2008. It would need local data and a trial before any use in Bangladesh. Nobody should be refused care because of this score.

## Run it

```bash
pip install -r requirements.txt
python readmission.py    # under a minute
```

## Credits

Data: Clore, Cios, DeShazo and Strack (2014), [Diabetes 130-US Hospitals](https://doi.org/10.24432/C5230J), UCI, CC BY 4.0.
