# Phase 9 Literature Review

## Method

The review was carried out with web searches on 2026-11-21. Every entry was checked against at least one authoritative record: the publisher page, DOI landing page, IEEE Xplore, arXiv, ACM, JMLR, PMC, a university repository, or the dataset repository. Entries whose bibliographic details could not be confirmed were left out. In particular, no reference to the Friedman gradient-boosting paper or the scikit-learn paper is given, because they were not checked in this session.

Findings quoted from each paper are limited to what its abstract or record states. The "limitations for this project" column is this project's own assessment. The full structured table (29 entries, 15 fields) is `reports/phase9_literature_comparison.csv`.

Classification of sources: 19 journal articles, 6 conference papers or book chapters, 2 arXiv reports (L5, L6), and 2 dataset records (L8, L9). The ME-AD author list (L9) is taken from the project's Phase 8A registry, which recorded it from the Zenodo record; this session confirmed the MERL release page but not the author list itself.

## 1. Robot failure diagnosis using machine learning

**Seabra Lopes and Camarinha-Matos (1998) [L1]** studied failure diagnosis in a robotized pick-and-place operation and showed that feature transformation strongly affects what can be learned. Their data became the UCI Robot Execution Failures benchmark (LP1-LP5). The earlier supervision architecture by **Camarinha-Matos, Seabra Lopes and Barata (1996) [L2]** explains the task context. These works predate modern leakage-aware evaluation. This project found that LP2 and LP3 hold identical sensor data and that every LP4 sequence reappears in LP5, so results on separate LP files are not independent replications.

**Lei et al. (2020) [L16]** review intelligent fault diagnosis from traditional ML through deep and transfer learning. They identify transfer across operating conditions as a central open problem, mostly for rotating machinery. **Jardine, Lin and Banjevic (2006) [L15]** separate diagnostics (detecting and isolating a fault that has occurred) from prognostics (predicting future failure or remaining useful life). This project adopts that distinction: its data support diagnostics only.

## 2. Robotic manipulation failure detection

**Thoduka et al. (2024) [L3]** introduced the Handover Failure Detection dataset, with failures caused by the human participant, and gave video-based baselines (3D CNN and temporal action segmentation). This project uses only the wrench stream, so its results cannot be compared directly with those baselines. **Inceoglu et al. (2021) [L10]** fused RGB, depth and audio in FINO-Net and reported 98.60% detection and 87.31% classification accuracy on 229 Baxter manipulations. These multimodal deep approaches differ from the tabular proprioceptive models used here.

## 3. Force/torque and proprioceptive failure and collision detection

**Haddadin, De Luca and Albu-Schäffer (2017) [L12]** survey model-based collision detection, isolation and identification with proprioceptive sensors. **Zhang et al. (2021) [L7]** combined supervised learning and Bayesian decision theory on KUKA LWR4+ joint torques. They reported collision detection and classification within 20 ms at 99.6% accuracy. Their public windows form this project's KUKA dataset. Both results explain why high KUKA scores are expected, while the missing session identifiers mean this project's 0.989 may be optimistic.

## 4. Industrial robot condition monitoring

**Qiao and Weiss (2016) [L14]** argue that robot PHM needs performance metrics, test methods and reference datasets for verification and validation. The AURSAD reports by **Leporowski et al. (2021) [L5, L6]** provide a UR3e screwdriving dataset with induced anomalies and a deep-learning use case. **Tyrovolas et al. (2024) [L8]** released UR3 CobotOps with grip-loss and protective-stop flags. Neither dataset paper discusses partitioning by session or recording. This project found 964 AURSAD recordings in exact duplicate pairs (60 pairs with conflicting labels) in the distributed file.

## 5. Robot anomaly detection

**Brockmann et al. (2024) [L4]** introduced voraus-AD for semi-supervised anomaly detection on robot machine data and proposed MVT-Flow, which outperformed earlier baselines by 6.2% AUROC. **Park, Hoshi and Kemp (2018) [L11]** used an LSTM-VAE on 1555 robot-assisted feeding executions and reported AUC 0.8710, above five baselines. The ME-AD release (2026) [L9] documents a real progressive actuator fault (lubricant loss) on a Mitsubishi arm. **Grambow et al. (2026) [L13]** evaluated autoencoder-based detectors across cabling, screwing and polishing tasks and found that subtle polishing failures stayed undetected. The method references are Isolation Forest **[L17]**, One-Class SVM **[L18]** and the survey by **Chandola, Banerjee and Kumar (2009) [L19]**.

## 6. Cross-domain and cross-robot generalisation

**Wilson and Cook (2020) [L28]** survey unsupervised deep domain adaptation, which uses unlabelled target-domain data to reduce shift. **Lei et al. (2020) [L16]** name transfer learning as the route to cross-condition fault diagnosis. Among the reviewed robot papers, the dataset releases [L3, L4, L5, L7, L8, L9] each present one platform set-up, except Handover. The reviewed works do not report a failure-transfer experiment across these specific robot datasets. This review does not establish that no such work exists elsewhere.

## 7. Explainable AI in robotics

**Lundberg and Lee (2017) [L22]** define SHAP values as a unified additive attribution. **Anjomshoae et al. (2019) [L23]** found in a systematic review that much explainable-robotics work is conceptual or lacks evaluation. Both support the cautious position taken here: attributions describe the model's dependence on inputs, not physical failure mechanisms.

## 8. Multi-dataset machine learning and evaluation validity

**Kaufman et al. (2012) [L24]** formalised leakage and showed it can be avoided with disciplined data management. **Varma and Simon (2006) [L25]** showed that tuning with cross-validation biases its error estimate, while nested CV is almost unbiased. **Cawley and Talbot (2010) [L26]** showed that model-selection over-fitting can be as large as the differences between algorithms. **Kapoor and Narayanan (2023) [L27]** found leakage in 294 papers across 17 fields; in their case study, correcting it removed the apparent advantage of complex models. These works ground the project's nested CV, group-aware partitions, duplicate removal and the decision to quote only unseen-setting voraus-AD results.

## 9. Temporal sensor analysis

**Ismail Fawaz et al. (2019) [L29]** benchmarked deep time-series classifiers on 97 datasets (8730 trained models). This project summarises each window or recording with statistics instead, which suits small datasets but discards temporal structure. Temporal models are future work.

## 10. Robot health monitoring architectures

**Qiao and Weiss [L14]** and **Jardine et al. [L15]** describe monitoring architectures as data acquisition, processing, diagnosis, prognosis and decision-making. This project implements acquisition from recorded files, processing, diagnosis and detection, and a decision-support display. It does not implement prognosis or maintenance decisions.

## Summary of what the literature shows

1. Robot failure and anomaly datasets are each recorded on a single platform set-up with their own sensors and labels [L3-L9].
2. High reported accuracies exist for specific tasks (collision 99.6% [L7]; manipulation detection 98.60% [L10]) under each paper's own protocol.
3. Generality across tasks is limited even within one group's study [L13].
4. Leakage and selection bias can materially inflate reported results [L24-L27].
5. Explanations in robotics are often unevaluated [L23].

## References

| ID | Reference |
|---|---|
| L1 | L. Seabra Lopes, L. M. Camarinha-Matos, "Feature Transformation Strategies for a Robot Learning Problem," in *Feature Extraction, Construction and Selection*, Springer, 1998. doi:10.1007/978-1-4615-5725-8_23 |
| L2 | L. M. Camarinha-Matos, L. Seabra Lopes, J. Barata, "Integration and learning in supervision of flexible assembly systems," *IEEE Trans. Robotics and Automation*, 12:202-219, 1996. |
| L3 | S. Thoduka, N. Hochgeschwender, J. Gall, P. G. Plöger, "A Multimodal Handover Failure Detection Dataset and Baselines," IEEE ICRA, 2024. arXiv:2402.18319. Data: doi:10.5281/zenodo.10708763 |
| L4 | J. T. Brockmann, M. Rudolph, B. Rosenhahn, B. Wandt, "The voraus-AD Dataset for Anomaly Detection in Robot Applications," *IEEE Trans. Robotics*, 40:438-451, 2024. doi:10.1109/TRO.2023.3332224 |
| L5 | B. Leporowski, D. Tola, C. Hansen, A. Iosifidis, "AURSAD: Universal Robot Screwdriving Anomaly Detection Dataset," arXiv:2102.01409, 2021. Data: doi:10.5281/zenodo.4559556 |
| L6 | B. Leporowski, D. Tola, C. Hansen, A. Iosifidis, "Detecting Faults during Automatic Screwdriving: A Dataset and Use Case of Anomaly Detection for Automatic Screwdriving," arXiv:2107.01955, 2021. |
| L7 | Z. Zhang, K. Qian, B. W. Schuller, D. Wollherr, "An Online Robot Collision Detection and Identification Scheme by Supervised Learning and Bayesian Decision Theory," *IEEE Trans. Automation Science and Engineering*, 18(3):1144-1156, 2021. doi:10.1109/TASE.2020.2997094. Data: doi:10.5281/zenodo.6461868 |
| L8 | M. Tyrovolas, K. Aliev, D. Antonelli, C. Stylios, "UR3 CobotOps" [dataset], UCI Machine Learning Repository, 2024. doi:10.24432/C5J891 |
| L9 | G. Giacomuzzo et al., "ME-AD: Progressive Robotics Anomaly Detection Dataset" [dataset], Zenodo, 2026. doi:10.5281/zenodo.20817531; https://merl.com/research/downloads/ME-AD |
| L10 | A. Inceoglu, E. E. Aksoy, A. C. Ak, S. Sariel, "FINO-Net: A Deep Multimodal Sensor Fusion Framework for Manipulation Failure Detection," IEEE/RSJ IROS, pp. 6841-6847, 2021. doi:10.1109/IROS51168.2021.9636455 |
| L11 | D. Park, Y. Hoshi, C. C. Kemp, "A Multimodal Anomaly Detector for Robot-Assisted Feeding Using an LSTM-Based Variational Autoencoder," *IEEE Robotics and Automation Letters*, 3(3):1544-1551, 2018. arXiv:1711.00614 |
| L12 | S. Haddadin, A. De Luca, A. Albu-Schäffer, "Robot Collisions: A Survey on Detection, Isolation, and Identification," *IEEE Trans. Robotics*, 33(6):1292-1312, 2017. doi:10.1109/TRO.2017.2723903 |
| L13 | N. Grambow, L.-M. Fenner, F. Kempkes, P. Hotz, D. Wan, J. Krüger, K. Haninger, "Anomaly Detection for Generic Failure Monitoring in Robotic Assembly, Screwing and Manipulation," *IEEE Robotics and Automation Letters*, 2026. doi:10.1109/LRA.2026.3664647 |
| L14 | G. Qiao, B. A. Weiss, "Advancing Measurement Science to Assess Monitoring, Diagnostics, and Prognostics for Manufacturing Robotics," *Int. J. Prognostics and Health Management*, 2016. https://papers.phmsociety.org/index.php/ijphm/article/view/2410 |
| L15 | A. K. S. Jardine, D. Lin, D. Banjevic, "A review on machinery diagnostics and prognostics implementing condition-based maintenance," *Mechanical Systems and Signal Processing*, 20(7):1483-1510, 2006. doi:10.1016/j.ymssp.2005.09.012 |
| L16 | Y. Lei, B. Yang, X. Jiang, F. Jia, N. Li, A. K. Nandi, "Applications of machine learning to machine fault diagnosis: A review and roadmap," *Mechanical Systems and Signal Processing*, 138:106587, 2020. doi:10.1016/j.ymssp.2019.106587 |
| L17 | F. T. Liu, K. M. Ting, Z.-H. Zhou, "Isolation Forest," IEEE ICDM, pp. 413-422, 2008. doi:10.1109/ICDM.2008.17 |
| L18 | B. Schölkopf, J. C. Platt, J. Shawe-Taylor, A. J. Smola, R. C. Williamson, "Estimating the Support of a High-Dimensional Distribution," *Neural Computation*, 13(7):1443-1471, 2001. doi:10.1162/089976601750264965 |
| L19 | V. Chandola, A. Banerjee, V. Kumar, "Anomaly Detection: A Survey," *ACM Computing Surveys*, 41(3), Art. 15, 2009. doi:10.1145/1541880.1541882 |
| L20 | L. Breiman, "Random Forests," *Machine Learning*, 45:5-32, 2001. doi:10.1023/A:1010933404324 |
| L21 | P. Geurts, D. Ernst, L. Wehenkel, "Extremely Randomized Trees," *Machine Learning*, 63:3-42, 2006. doi:10.1007/s10994-006-6226-1 |
| L22 | S. M. Lundberg, S.-I. Lee, "A Unified Approach to Interpreting Model Predictions," NeurIPS 30, pp. 4765-4774, 2017. arXiv:1705.07874 |
| L23 | S. Anjomshoae, A. Najjar, D. Calvaresi, K. Främling, "Explainable Agents and Robots: Results from a Systematic Literature Review," AAMAS, pp. 1078-1088, 2019. |
| L24 | S. Kaufman, S. Rosset, C. Perlich, O. Stitelman, "Leakage in data mining: Formulation, detection, and avoidance," *ACM Trans. Knowledge Discovery from Data*, 2012. doi:10.1145/2382577.2382579 |
| L25 | S. Varma, R. Simon, "Bias in error estimation when using cross-validation for model selection," *BMC Bioinformatics*, 7:91, 2006. doi:10.1186/1471-2105-7-91 |
| L26 | G. C. Cawley, N. L. C. Talbot, "On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation," *JMLR*, 11:2079-2107, 2010. |
| L27 | S. Kapoor, A. Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science," *Patterns*, 4(9):100804, 2023. doi:10.1016/j.patter.2023.100804 |
| L28 | G. Wilson, D. J. Cook, "A Survey of Unsupervised Deep Domain Adaptation," *ACM Trans. Intelligent Systems and Technology*, 11(5):51, 2020. doi:10.1145/3400066 |
| L29 | H. Ismail Fawaz, G. Forestier, J. Weber, L. Idoumghar, P.-A. Muller, "Deep learning for time series classification: a review," *Data Mining and Knowledge Discovery*, 33(4):917-963, 2019. doi:10.1007/s10618-019-00619-1 |
