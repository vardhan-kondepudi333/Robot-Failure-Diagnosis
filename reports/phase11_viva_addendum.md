# Viva Addendum: Phase 11 and 12 Questions (28)

Use this together with `reports/phase10_final_viva_guide.md`. Numbers come from `reports/phase11_artifacts/`.

## Cross-robot learning curve

**Q1. What did you add after the main project?**
Five extra experiments and two dashboard pages:
- how many trials from a new robot are needed;
- raw time-series models;
- calibrated confidence and prediction sets;
- an anomaly-score percentile;
- event-level replay.

None of them changed the frozen models or earlier results.

**Q2. How many labelled trials does a new robot need?**
Moving from HSR to Kinova, about 32 labelled Kinova trials (8 per outcome) raise macro F1 from 0.134 to 0.492 (CI 0.384–0.580). A model trained on all 61 Kinova trials scores 0.529.

**Q3. With all target data, did adding the other robot help?**
The point estimate went from 0.529 to 0.572, but the confidence intervals overlap widely (0.421–0.695), so I do not claim an improvement.

**Q4. What is CORAL?**
CORrelation ALignment: it stretches and rotates the source robot's features so that their spread and correlations match the target robot's, using unlabelled target data only. *Example:* like adjusting one camera's colours to match another before comparing photos.

**Q5. Did CORAL work?**
Only when no target labels exist: HSR → Kinova improved from 0.134 to 0.237. Once labelled target trials are available, simple pooling is better. Zero-label transfer is still far below within-robot performance, so generalisation is still not demonstrated.

**Q6. Why is "target only" stuck at 0.097 for small k?**
The classifier settings were fixed to the frozen HSR model: gradient boosting that needs at least 20 samples per leaf. With 4–32 trials it cannot split, so it predicts one class. That is a property of the fixed setting, which I report rather than hide.

**Q7. Did you use the test set again? Isn't that leakage?**
The test trials were only scored, never used to choose anything. All Phase 11 choices (methods, k values, 10 seeds, the 90% level) were fixed in code before scoring, and every result is reported, including the negative ones. They are still secondary analyses of an already-used test set, and I say so.

## Raw time-series models

**Q8. What are MiniRocket and MultiRocket?**
They apply thousands of random convolution filters to the raw signal and summarise each filter's output, then train a simple linear (ridge) classifier. MultiRocket adds more summaries and also uses the signal's differences.

**Q9. Did they beat your features?**
No. On UCI none of them did better. After correcting for 27 tests, only LP3 with MultiRocket (−0.216) is significantly worse; the rest are "no evidence of a difference". With only 15 time steps and 47–162 records, physics features such as resultant force carry the useful information.

**Q10. Why not test them on Handover or voraus-AD?**
Their raw recordings are multi-gigabyte archives that were not available to the compute environment. I state this as a limitation rather than guess.

## Calibration and prediction sets

**Q11. What is calibration?**
A model is calibrated when "80% confident" really means right about 80% of the time. The expected calibration error (ECE) measures the gap.

**Q12. What is temperature scaling?**
One number T divides the model's log-probabilities. T > 1 softens over-confident predictions and T < 1 sharpens under-confident ones. It never changes which class is predicted. It reduced ECE for 5 of 6 models (4 significantly after correction), for example Handover 0.242 → 0.090.

**Q13. What is conformal prediction?**
Instead of one answer, the model gives a set of classes that contains the true class about 90% of the time, provided new data resemble the calibration data. A small set means confident; a large set means unsure.

**Q14. What is the difference between standard and class-conditional (Mondrian) conformal prediction, and why does it matter?**
Standard sets aim for 90% coverage overall, which the common "normal" class can satisfy alone. For UR3 grip lost, the set contained the true failure class only 5.5% of the time. Class-conditional sets use one threshold per class, which raised this to 67%. For safety, the rare failure class is the one that matters.

**Q15. Where did conformal prediction fail?**
voraus-AD with unseen settings. Calibration made the error worse, and the sets contained most of the 10 classes. The guarantee needs similar data, and the shift breaks it. The large sets correctly tell the user that the model does not know.

**Q16. What does AMBIGUOUS mean in the dashboard?**
The 90% prediction set contains more than one class, so the predicted category should be treated with caution. Most Handover and AURSAD predictions are ambiguous, which fits their macro F1 of about 0.49.

## Percentile and replay

**Q17. What is the anomaly-score percentile?**
The share of held-out normal recordings that scored lower. For example, 99 means more unusual than 99% of normal recordings. The decision threshold sits at the 95th percentile. It is a rank, not damage, and it works for all 10 detectors.

**Q18. Why propose it instead of the severity index?**
The severity index uses hand-chosen weights on uncalibrated UCI force counts and exists only for UCI. The percentile needs no weights, works everywhere and makes no physical claim. I kept the old index unchanged and labelled it experimental.

**Q19. Is Recorded Replay real-time monitoring?**
No. It replays recorded validation cycles row by row (about 1 second per row) through the frozen models, to show how alerts would appear over time. The robot is not connected.

**Q20. What did event-level replay reveal?**
On later test cycles:
- protective stops: 72.5% of events caught, at the same second they start, with about 6 false alarms per hour;
- grip loss: only 25% of events caught (88% on validation cycles);
- the unsupervised detector: 20% caught with 67 false alarms per hour, so it is not usable as an alarm.

Row-level macro F1 hid these differences.

## Commissioning data (Experiments F and G)

**Q21. Can voraus-AD's 0.300 be fixed?**
Mostly. Adding 5 labelled samples per class (50 in total) from the new recording settings and refitting the same configuration gives 0.763. The model was not useless; it was tuned to the old settings.

**Q22. Isn't that just testing on known settings again?**
Partly, and on purpose. It simulates a realistic deployment: label a few runs after installing the robot, then monitor that installation. It does not show generalisation to settings that are still unseen, and I say so.

**Q23. How did you fix the ME-AD detectors without fault labels?**
Anomaly detectors only need normal data. I re-standardised the frozen detector's inputs using the first 2–10 healthy cycles of the new operation. ROC-AUC rose, for example, from 0.162 to 0.705 (task 6) with 2 cycles, and all four unseen tasks reached 0.75–1.00 with 10 cycles.

**Q24. Why is task 2 a perfect 1.000? Do you trust it?**
Not as a perfect fault detector. In ME-AD the faulty cycles are the last 50 of a degradation sequence, so part of the separation may come from drift along the sequence. I report it with that caveat.

## Research-level analysis (Phase 12)

**Q25. Why did you correct for multiple comparisons?**
I ran 27 comparisons. At a 5% level, one or two could look "significant" by chance. Holm–Bonferroni controls the chance of any false positive across the whole family. Eleven of the 27 results survive.

**Q26. Which of your claims did the correction weaken?**
Three: CORAL's zero-label gain, the 8-trial Kinova → HSR gain, and most of the "features beat MiniRocket" differences. I now describe these as not significant.

**Q27. What is a paired bootstrap test?**
Both systems are scored on exactly the same trials. I resample those trials 5,000 times and recompute the difference each time. The share of resamples on the wrong side of zero gives the p-value. Pairing removes the noise from which trials happen to be easy.

**Q28. What makes this research-level rather than a project report?**
- Pre-declared research questions and tests.
- Leakage-aware protocols.
- Confidence intervals and multiple-comparison control.
- Negative results reported.
- A threats-to-validity section.
- Model and dataset cards.
- A single command that regenerates every result.
- A paper whose tables are generated from the result files.

## Phase 13 strengthening

**Q29. Why did you not add more datasets?**
The environment used for Phase 13 could not download from Zenodo, UCI or Kaggle, and every dataset on my drive was already integrated. I documented the best candidate (TuLAUT, IEEE Access 2023) and a procedure for adding it under the same protocol, including a licence check, instead of claiming data I do not have.

**Q30. You added 81 features and they did not help. Is that a failure?**
No, it is a result. With the classifier fixed, none of the ten comparisons was significant after Holm correction. That supports my main claim: the remaining errors come from shift between settings, operations and robots, not from missing features.

**Q31. Why does gradient boosting score 0.119 on LP2?**
LP2 has only 47 records. The fixed gradient-boosting setting needs at least 20 samples per leaf, which leaves no possible split in a training fold, so it predicts the majority class. I report those two comparisons as uninformative instead of re-tuning after seeing the result, because re-tuning would bias the test.

**Q32. Why not deploy the ensembles?**
None of the six ensemble differences was significant after correction, and on three tasks the ensemble was already worse on validation. A more complex model without evidence of gain is not worth the extra maintenance.

**Q33. What did the robustness test show?**
In simulation, most served models keep 84–98% of their macro F1 under moderate input noise, but the UR3 protective-stop model loses 24% at a very small noise level. Losing one sensor is usually harmless, but each task has one to five critical signals. This is a simulated stress test, not a measurement of real faults.

---

## Optional Phase 11 demo (about 2 minutes, after the main demo script)

| Step | Page | What to do | What to say |
|---|---|---|---|
| 1 | Failure Classification | Dataset **Handover**, demonstration sample, then **Run classification** | "Calibrated confidence 0.737, and the 90% set is AMBIGUOUS: no approach or drop. The model is honest that it is unsure." |
| 2 | Failure Classification | Dataset **KUKA**, then **Run classification** | "Here the set has a single class: the model is confident, and its calibration error is only 0.014." |
| 3 | Recorded Replay | Keep cycle 170, then **Play replay from the start** | "This replays a recorded cycle second by second. The protective stop at 5 s is caught immediately. This is replay, not live monitoring." |
| 4 | Research Extensions | Scroll to chart A | "With about 32 labelled Kinova trials, the transferred model reaches 0.49, against 0.53 for a Kinova-only model." |
