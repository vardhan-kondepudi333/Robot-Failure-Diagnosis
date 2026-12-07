// Phase 10F: final B.Tech presentation (18 slides). All numbers come from reports/phase9_consolidated_results.csv
// and were re-verified in reports/phase10_final_results_verification.md.
const pptxgen = require('pptxgenjs');
const React = require('react');
const ReactDOMServer = require('react-dom/server');
const sharp = require('sharp');
const fa = require('react-icons/fa');
const { applyTheme } = require(process.env.SKILL + '/scripts/apply_theme.js');

const FIG = '/home/claude/proj/reports/figures/phase9/';
const ARCH = '/home/claude/out/reports/figures/phase10_final_system_architecture.png';
const DASH = '/tmp/dash_crop.png';
const F11 = '/home/claude/proj/reports/figures/phase11/';
const HAND = '/tmp/hand_crop.png';
const REPLAY = '/tmp/replay_crop.png';
const F13 = '/home/claude/proj/reports/figures/phase13/';
const THEME = {
  name: 'Robot Diagnosis', headFontFace: 'Cambria', bodyFontFace: 'Calibri',
  colors: { dk1: '1B2533', lt1: 'FFFFFF', dk2: '22364D', lt2: 'EEF2F6', accent1: 'E0901B', accent2: '2E6F95', accent3: '3C8D5A',
    accent4: 'B4432F', accent5: '7A8794', accent6: '5B4B8A', hlink: '2E6F95', folHlink: '5B4B8A' } };
const HEX = THEME.colors;
const NOTES = {}; require('fs').readFileSync('/home/claude/proj/presentation/phase11_presentation_notes.md','utf8').split(/^## Slide /m).slice(1).forEach(b => { const n = parseInt(b); NOTES[n] = b.split('\n').slice(1).join(' ').trim(); });

async function icon(Comp, color) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: '#' + color, size: 256 }));
  const buf = await sharp(Buffer.from(svg)).resize(256, 256).png().toBuffer();
  return 'image/png;base64,' + buf.toString('base64');
}

(async () => {
  const pres = new pptxgen();
  pres.layout = 'LAYOUT_WIDE'; // 13.33 x 7.5
  pres.title = 'Comparative ML-Based Robot Failure Diagnosis: A Leakage-Aware Evaluation';
  pres.author = 'K. Rakshith, K. Vardhan'; pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  const C = pres.SchemeColor;

  // ---------- layouts ----------
  pres.defineSlideMaster({ title: 'DARK', background: { color: C.text2 },
    objects: [{ placeholder: { options: { name: 'title', type: 'title', x: 0.8, y: 2.0, w: 11.7, h: 1.9, fontSize: 36, bold: true, color: C.background1, valign: 'bottom', fontFace: THEME.headFontFace }, text: '' } },
      { placeholder: { options: { name: 'body', type: 'body', x: 0.8, y: 4.05, w: 11.7, h: 1.2, fontSize: 18, color: C.background2, valign: 'top' }, text: '' } }] });
  pres.defineSlideMaster({ title: 'CONTENT', background: { color: C.background1 },
    objects: [{ placeholder: { options: { name: 'title', type: 'title', x: 0.6, y: 0.35, w: 12.1, h: 0.85, fontSize: 32, bold: true, color: C.text2, valign: 'middle', fontFace: THEME.headFontFace }, text: '' } },
      { text: { text: 'Leakage-aware robot failure diagnosis · B.Tech final project', options: { x: 0.6, y: 7.05, w: 8, h: 0.3, fontSize: 10, color: C.accent5 } } }],
    slideNumber: { x: 12.2, y: 7.05, w: 0.6, h: 0.3, fontSize: 10, color: C.accent5, align: 'right' } });

  let sec = '';
  const KEEP = new Set([1, 3, 5, 7, 8, 9, 12, 13, 16, 17, 19, 20, 14, 22, 23]); let orig = 0;
  const dummy = new Proxy(function () {}, { get: () => dummy, apply: () => dummy });
  const add = (master, section) => { orig++; if (!KEEP.has(orig)) return dummy; if (section !== sec) { pres.addSection({ title: section }); sec = section; } return pres.addSlide({ masterName: master, sectionTitle: section }); };
  const T = (s, txt) => s.addText(txt, { placeholder: 'title' });
  const card = (s, x, y, w, h, fill, name) => s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: fill }, rectRadius: 0.08, objectName: name });
  const text = (s, t, o) => s.addText(t, Object.assign({ isTextBox: true, margin: 0, color: C.text1, fontSize: 15, valign: 'top' }, o));
  const caption = (s, t, y = 6.62) => text(s, t, { x: 0.6, y, w: 12.1, h: 0.35, fontSize: 11, color: C.accent5, italic: true });
  const img = (s, path, x, y, w, h, alt) => s.addImage({ path, x, y, w, h, altText: alt });
  const fitImg = (s, path, ratio, x, y, maxW, maxH, alt) => { let w = maxW, h = w / ratio; if (h > maxH) { h = maxH; w = h * ratio; } img(s, path, x + (maxW - w) / 2, y, w, h, alt); };
  const ic = {};
  for (const [k, comp, col] of [['robot', fa.FaRobot, HEX.accent1], ['wave', fa.FaWaveSquare, HEX.accent2], ['brain', fa.FaBrain, HEX.accent3], ['db', fa.FaDatabase, HEX.accent2],
    ['warn', fa.FaExclamationTriangle, HEX.accent4], ['search', fa.FaSearch, HEX.accent1], ['check', fa.FaCheckCircle, HEX.accent3], ['ban', fa.FaBan, HEX.accent4],
    ['layers', fa.FaLayerGroup, HEX.accent6], ['chart', fa.FaChartBar, HEX.accent2], ['lock', fa.FaLock, HEX.accent1], ['road', fa.FaRoad, HEX.accent3], ['exchange', fa.FaExchangeAlt, HEX.accent4],
    ['clock', fa.FaHourglassHalf, HEX.accent5], ['plug', fa.FaPlug, HEX.accent5], ['ruler', fa.FaRulerCombined, HEX.accent6]]) ic[k] = await icon(comp, col);
  const iconCircle = (s, key, x, y, d = 0.62) => { s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: C.background2 }, line: { color: C.background2 } }); s.addImage({ data: ic[key], x: x + d * 0.2, y: y + d * 0.2, w: d * 0.6, h: d * 0.6, altText: key + ' icon' }); };

  // 1 Title
  let s = add('DARK', 'Introduction');
  s.addText('Comparative Machine Learning-Based Robot Failure Diagnosis Across Heterogeneous Robotic Datasets: A Leakage-Aware Evaluation', { placeholder: 'title' });
  s.addText([{ text: 'B.Tech Final Project · Intelligent Robot Health Monitoring Using Machine Learning', options: { breakLine: true } },
    { text: 'K. Rakshith (BL.EN.U4RAE24027) · K. Vardhan (BL.EN.U4RAE24034) · Dept. of Mechanical Engineering, Amrita Vishwa Vidyapeetham, Bengaluru', options: { fontSize: 14, color: C.accent1, breakLine: true } },
    { text: 'Faculty Advisor: Mr. Prakash Marimuthu', options: { fontSize: 14, color: C.accent1 } }], { placeholder: 'body' });
  s.addImage({ data: ic.robot, x: 0.8, y: 0.8, w: 0.9, h: 0.9, altText: 'robot icon' });
  s.addNotes(NOTES[1]);

  // 2 Introduction
  s = add('CONTENT', 'Introduction'); T(s, 'Robots fail, and their sensors record it');
  const intro = [['robot', 'Failures happen', 'Collisions, obstructions, dropped parts, failed handovers, screwdriving faults and actuator wear.'],
    ['wave', 'Sensors record them', 'Force/torque, joint torque, motor current and controller signals are logged during every execution.'],
    ['brain', 'ML diagnoses them', 'Classifiers name the failure type; anomaly detectors flag executions that differ from normal ones.']];
  intro.forEach(([k, h, b], i) => { const x = 0.6 + i * 4.1; card(s, x, 1.55, 3.8, 3.3, C.background2, 'intro card ' + (i + 1)); iconCircle(s, k, x + 0.3, 1.8, 0.75);
    text(s, h, { x: x + 0.3, y: 2.75, w: 3.2, h: 0.45, fontSize: 20, bold: true, color: C.text2, fontFace: THEME.headFontFace }); text(s, b, { x: x + 0.3, y: 3.3, w: 3.2, h: 1.45, fontSize: 15 }); });
  card(s, 0.6, 5.2, 12.1, 1.2, C.text2, 'diagnosis vs prognosis');
  text(s, [{ text: 'Diagnosis ', options: { bold: true, color: C.accent1 } }, { text: 'identifies a failure that has already happened in a recording. ', options: { color: C.background1 } },
    { text: 'Prognosis ', options: { bold: true, color: C.accent1 } }, { text: 'forecasts future failures. This project does diagnosis only.', options: { color: C.background1 } }],
    { x: 0.9, y: 5.4, w: 11.5, h: 0.8, fontSize: 18, valign: 'middle' });
  s.addNotes(NOTES[2]);

  // 3 Problem statement
  s = add('CONTENT', 'Introduction'); T(s, 'Problem statement');
  card(s, 0.6, 1.45, 12.1, 1.75, C.background2, 'problem quote');
  text(s, 'How can recorded sensor data from different public robot datasets be used to diagnose execution failures and detect abnormal executions with standard machine learning, using evaluation designs that prevent data leakage, and how well do the models hold up when recording conditions, operations or robots change?',
    { x: 0.95, y: 1.65, w: 11.4, h: 1.4, fontSize: 18, italic: true, color: C.text2, valign: 'middle' });
  [['db', 'Heterogeneous data', 'Seven datasets, eight robot platforms, different sensors, units and labels'],
    ['warn', 'Leakage risk', 'Repeated settings, duplicates and overlapping windows can inflate scores'],
    ['exchange', 'Unknown transfer', 'Does a model trained on one robot or setting still work on another?']].forEach(([k, h, b], i) => {
    const x = 0.6 + i * 4.1; iconCircle(s, k, x, 3.65, 0.7); text(s, h, { x: x + 0.9, y: 3.65, w: 3.0, h: 0.4, fontSize: 19, bold: true, color: C.text2 });
    text(s, b, { x: x + 0.9, y: 4.1, w: 3.0, h: 1.4, fontSize: 15 }); });
  s.addNotes(NOTES[3]);

  // 4 Motivation
  s = add('CONTENT', 'Introduction'); T(s, 'Motivation: the evaluation design can change the answer');
  card(s, 0.6, 1.5, 5.6, 4.7, C.text2, 'stat card');
  text(s, 'voraus-AD failure diagnosis, macro F1', { x: 0.95, y: 1.8, w: 5, h: 0.4, fontSize: 16, color: C.background2 });
  text(s, '0.975', { x: 0.95, y: 2.3, w: 5, h: 1.0, fontSize: 60, bold: true, color: C.background1, fontFace: THEME.headFontFace });
  text(s, 'same recording settings in training and test (optimistic)', { x: 0.95, y: 3.3, w: 5, h: 0.4, fontSize: 14, color: C.background2 });
  text(s, '0.300', { x: 0.95, y: 3.95, w: 5, h: 1.0, fontSize: 60, bold: true, color: C.accent1, fontFace: THEME.headFontFace });
  text(s, 'recording settings held out (honest result, served)', { x: 0.95, y: 4.95, w: 5, h: 0.4, fontSize: 14, color: C.background2 });
  text(s, [{ text: 'Public robot failure datasets exist, but each is studied alone.', options: { bullet: true, breakLine: true } },
    { text: 'Data leakage, meaning test information reaching training, makes models look better than they are.', options: { bullet: true, breakLine: true } },
    { text: 'Few studies compare several robot datasets with the same strict rules.', options: { bullet: true, breakLine: true } },
    { text: 'A careful, honest comparison is a realistic B.Tech contribution; a new algorithm is not needed.', options: { bullet: true } }],
    { x: 6.7, y: 1.6, w: 6.0, h: 4.5, fontSize: 17, paraSpaceAfter: 12 });
  s.addNotes(NOTES[4]);

  // 5 Objectives
  s = add('CONTENT', 'Research design'); T(s, 'Research objectives and outcome');
  const obj = [['O1', 'Diagnose recorded failures with ML', 'Achieved', C.accent3], ['O2', 'Integrate heterogeneous datasets', 'Achieved', C.accent3], ['O3', 'Compare classification algorithms', 'Partial', C.accent1],
    ['O4', 'Unsupervised anomaly detection', 'Partial', C.accent1], ['O5', 'Abnormality assessment (UCI)', 'Experimental', C.accent1], ['O6', 'Explainable diagnosis', 'Achieved', C.accent3],
    ['O7', 'Generalisation across conditions and robots', 'Not shown', C.accent4], ['O8', 'Unified prediction architecture', 'Achieved', C.accent3], ['O9', 'Interactive dashboard', 'Achieved', C.accent3]];
  obj.forEach(([id, d, st, col], i) => { const x = 0.6 + (i % 3) * 4.1, y = 1.5 + Math.floor(i / 3) * 1.65; card(s, x, y, 3.8, 1.4, C.background2, 'objective ' + id);
    text(s, id, { x: x + 0.25, y: y + 0.2, w: 0.7, h: 0.4, fontSize: 18, bold: true, color: C.text2 }); text(s, d, { x: x + 0.25, y: y + 0.62, w: 3.3, h: 0.7, fontSize: 15 });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x + 2.15, y: y + 0.2, w: 1.45, h: 0.36, fill: { color: col }, line: { color: col }, rectRadius: 0.06 });
    text(s, st, { x: x + 2.15, y: y + 0.2, w: 1.45, h: 0.36, fontSize: 12, bold: true, color: C.background1, align: 'center', valign: 'middle' }); });
  caption(s, 'Status taken from the Phase 9 report (Table 3.3). Prognosis and remaining useful life were original goals and were not achieved.', 6.5);
  s.addNotes(NOTES[5]);

  // 6 Literature review
  s = add('CONTENT', 'Research design'); T(s, 'Literature review: 29 verified sources');
  const lit = [['Robot failure diagnosis', 'Seabra Lopes & Camarinha-Matos; Lei et al.; Jardine et al.', 'Origin of UCI data; diagnosis is not prognosis'],
    ['Manipulation and collisions', 'Thoduka et al. (Handover); Zhang et al. (KUKA, 99.6%); Haddadin et al.', 'High scores under each paper\'s own protocol'],
    ['Robot anomaly detection', 'voraus-AD (MVT-Flow); LSTM-VAE; ME-AD; Grambow et al.', 'Detectors rarely generalise across tasks'],
    ['Evaluation validity', 'Kaufman et al.; Varma & Simon; Cawley & Talbot; Kapoor & Narayanan', 'Leakage and selection bias inflate results'],
    ['Explainability', 'SHAP (Lundberg & Lee); Anjomshoae et al.', 'Attribution is not physical causation']];
  const rows = [[{ text: 'Theme', options: { bold: true, color: C.background1, fill: { color: C.text2 } } }, { text: 'Key works', options: { bold: true, color: C.background1, fill: { color: C.text2 } } }, { text: 'What it means for this project', options: { bold: true, color: C.background1, fill: { color: C.text2 } } }]]
    .concat(lit.map((r, i) => r.map(t => ({ text: t, options: { fill: { color: i % 2 ? C.background1 : C.background2 } } }))));
  s.addTable(rows, { x: 0.6, y: 1.45, w: 12.1, colW: [3.0, 5.0, 4.1], fontSize: 14, color: C.text1, border: { type: 'solid', pt: 0.5, color: 'D5DCE3' }, rowH: 0.78, valign: 'middle', margin: 0.08 });
  caption(s, 'Full list with DOIs: reports/phase9_literature_review.md and phase9_literature_comparison.csv.', 6.5);
  s.addNotes(NOTES[6]);

  // 7 Research gap
  s = add('CONTENT', 'Research design'); T(s, 'Research gap and contribution');
  [['search', 'Gap', 'In the reviewed sources, each robot dataset is evaluated on its own. Leakage-aware splits, fixed detector thresholds and shift tests are not reported together.'],
    ['layers', 'What this project adds', 'One leakage-aware comparison of seven datasets; measured effect of evaluation design; data-quality findings (e.g. 964 duplicate AURSAD recordings); a checksum-verified interface and dashboard.'],
    ['ban', 'What it does not claim', 'No new algorithm, no failure prognosis or RUL, no live robot monitoring, no cross-robot generalisation.']].forEach(([k, h, b], i) => {
    const x = 0.6 + i * 4.1; card(s, x, 1.5, 3.8, 4.1, i === 2 ? 'FBEDEA' : C.background2, 'gap card ' + (i + 1)); iconCircle(s, k, x + 0.3, 1.75, 0.75);
    text(s, h, { x: x + 0.3, y: 2.7, w: 3.2, h: 0.45, fontSize: 20, bold: true, color: C.text2, fontFace: THEME.headFontFace }); text(s, b, { x: x + 0.3, y: 3.25, w: 3.2, h: 2.2, fontSize: 15 }); });
  caption(s, 'The gap is stated for the reviewed literature only; the review does not prove that no such work exists elsewhere.', 5.85);
  s.addNotes(NOTES[7]);

  // 8 Methodology
  s = add('CONTENT', 'Method'); T(s, 'Proposed methodology');
  fitImg(s, ARCH, 0.85, 0.6, 1.3, 4.7, 5.25, 'Final system architecture: seven datasets to dashboard');
  text(s, [{ text: 'One pipeline per dataset; models are never mixed across datasets.', options: { bullet: true, breakLine: true } },
    { text: 'Data are audited and checksummed before use.', options: { bullet: true, breakLine: true } },
    { text: 'Splits are made before features are fitted, by group, trial, setting or time.', options: { bullet: true, breakLine: true } },
    { text: 'Models are chosen on validation data, frozen with SHA-256, then tested once.', options: { bullet: true, breakLine: true } },
    { text: 'Predictions are served through one interface to a 15-page dashboard.', options: { bullet: true, breakLine: true } },
    { text: 'Not included: live robot, forecasting, RUL or a validated health score.', options: { bullet: true, color: C.accent4 } }],
    { x: 5.9, y: 1.5, w: 6.8, h: 4.9, fontSize: 17, paraSpaceAfter: 12 });
  s.addNotes(NOTES[8]);

  // 9 Datasets
  s = add('CONTENT', 'Method'); T(s, 'Seven public datasets, eight robot platforms');
  const ds = [['UCI Robot Execution Failures', 'Not named', 'Wrist force/torque, 15 × 6 window', '461 windows'], ['Handover Failure Detection', 'Toyota HSR, Kinova Gen3', '6-axis wrench', '575 trials'],
    ['UR3 CobotOps', 'Universal Robots UR3', 'Joint currents, speeds (~1 Hz)', '7,355 rows'], ['voraus-AD', 'Yu-Cobot', '130 controller signals (100 Hz)', '2,122 samples'],
    ['KUKA LWR4+ collisions', 'KUKA LWR4+', '7 joint torques (1 kHz)', '28,641 windows'], ['AURSAD', 'UR3e + screwdriver', 'Currents, TCP force/torque (100 Hz)', '1,500 recordings*'],
    ['ME-AD', 'Mitsubishi RV-7FM', 'Joint torque, velocity, acceleration', '120 cycles per task']];
  const hdr = ['Dataset', 'Robot', 'Sensors', 'Usable data'].map(t => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text2 } } }));
  s.addTable([hdr].concat(ds.map((r, i) => r.map(t => ({ text: t, options: { fill: { color: i % 2 ? C.background1 : C.background2 } } })))),
    { x: 0.6, y: 1.4, w: 12.1, colW: [3.4, 2.9, 3.8, 2.0], fontSize: 14, color: C.text1, border: { type: 'solid', pt: 0.5, color: 'D5DCE3' }, rowH: 0.6, valign: 'middle', margin: 0.08 });
  caption(s, '* AURSAD: 2,042 recordings became 1,500 after removing 964 recordings in exact duplicate pairs (60 pairs had conflicting labels). 17 tasks in total: 11 classification, 6 anomaly detection.', 6.4);
  s.addNotes(NOTES[9]);

  // 10 Preprocessing and features
  s = add('CONTENT', 'Method'); T(s, 'Data preprocessing and feature extraction');
  fitImg(s, FIG + 'fig06_feature_engineering.png', 2.17, 0.6, 1.35, 7.6, 3.6, 'Feature engineering workflow (Phase 9 Figure 6)');
  text(s, [{ text: 'Dataset-specific readers, resampling and windowing', options: { bullet: true, breakLine: true } },
    { text: 'Statistics per signal: mean, std, min, max, RMS', options: { bullet: true, breakLine: true } },
    { text: 'Physics features: resultant force |F| and torque |T|', options: { bullet: true, breakLine: true } },
    { text: '39 to 650 features per task', options: { bullet: true, breakLine: true } },
    { text: 'Imputer and scaler fitted on training rows only', options: { bullet: true } }], { x: 8.5, y: 1.45, w: 4.2, h: 3.9, fontSize: 16, paraSpaceAfter: 10 });
  card(s, 0.6, 5.3, 12.1, 1.05, C.background2, 'equation box');
  text(s, '|F|(t) = √(Fx² + Fy² + Fz²)      RMS = √( (1/n) Σ xᵢ² )      Example: a UCI window of 15 steps × 6 channels gives 122 combined features', { x: 0.9, y: 5.4, w: 11.5, h: 0.85, fontSize: 16, color: C.text2, valign: 'middle' });
  s.addNotes(NOTES[10]);

  // 11 Models
  s = add('CONTENT', 'Method'); T(s, 'Machine learning models');
  card(s, 0.6, 1.45, 6.6, 4.95, C.background2, 'classifier card');
  text(s, 'Served classifiers (chosen on validation data)', { x: 0.9, y: 1.6, w: 6.1, h: 0.4, fontSize: 18, bold: true, color: C.text2 });
  const mrows = [['Extra Trees', 'UCI LP1, LP4'], ['Gradient Boosting', 'UCI LP2, LP3; UR3 protective stop'], ['Random Forest', 'UCI LP5; UR3 grip lost; voraus-AD; KUKA'],
    ['Hist Gradient Boosting', 'Handover outcome'], ['Logistic Regression', 'AURSAD screw diagnosis']];
  s.addTable(mrows.map(r => r.map((t, j) => ({ text: t, options: { bold: j === 0 } }))), { x: 0.9, y: 2.15, w: 6.0, colW: [2.5, 3.5], fontSize: 15, color: C.text1, border: { type: 'solid', pt: 0.5, color: 'D5DCE3' }, rowH: 0.62, valign: 'middle', fill: { color: C.background1 } });
  text(s, 'Candidates also tried: RBF-SVM, k-nearest neighbours.', { x: 0.9, y: 5.5, w: 6.0, h: 0.6, fontSize: 13, color: C.accent5 });
  card(s, 7.5, 1.45, 5.2, 4.95, C.background2, 'detector card');
  text(s, 'Anomaly detectors', { x: 7.8, y: 1.6, w: 4.6, h: 0.4, fontSize: 18, bold: true, color: C.text2 });
  text(s, [{ text: 'Isolation Forest (served): trained on normal data only; isolates unusual points with random splits.', options: { bullet: true, breakLine: true } },
    { text: 'Threshold fixed at the 95th percentile of normal validation scores.', options: { bullet: true, breakLine: true } },
    { text: 'One-Class SVM and Mahalanobis distance: comparison only, not served.', options: { bullet: true, breakLine: true } },
    { text: 'Four UCI detectors are stored inside the LP1, LP2, LP4 and LP5 bundles.', options: { bullet: true } }], { x: 7.8, y: 2.15, w: 4.6, h: 4.0, fontSize: 15, paraSpaceAfter: 10 });
  s.addNotes(NOTES[11]);

  // 12 Leakage-aware evaluation
  s = add('CONTENT', 'Method'); T(s, 'Leakage-aware evaluation');
  fitImg(s, FIG + 'fig07_evaluation_methodology.png', 2.09, 0.6, 1.35, 7.3, 3.5, 'Evaluation methodology per dataset (Phase 9 Figure 7)');
  text(s, [{ text: 'Leakage = test information reaching training.', options: { bold: true, breakLine: true } },
    { text: 'UCI: repeated nested group-aware cross-validation', options: { bullet: true, breakLine: true } },
    { text: 'Handover: official locked test set', options: { bullet: true, breakLine: true } },
    { text: 'voraus-AD: whole recording settings held out', options: { bullet: true, breakLine: true } },
    { text: 'AURSAD: duplicates removed before splitting', options: { bullet: true, breakLine: true } },
    { text: 'ME-AD: official cycle ranges', options: { bullet: true } }], { x: 8.2, y: 1.45, w: 4.5, h: 3.8, fontSize: 15, paraSpaceAfter: 8 });
  card(s, 0.6, 5.2, 12.1, 1.15, C.text2, 'metric box');
  text(s, [{ text: 'Main metric: macro F1 ', options: { bold: true, color: C.accent1 } }, { text: 'is the average F1 over all classes, so a rare failure class counts as much as the common normal class. Accuracy alone can look high just by predicting "normal".', options: { color: C.background1 } }],
    { x: 0.9, y: 5.3, w: 11.5, h: 0.95, fontSize: 16, valign: 'middle' });
  s.addNotes(NOTES[12]);

  // 13 Results
  s = add('CONTENT', 'Results'); T(s, 'Experimental results: macro F1 from 0.300 to 0.989');
  const labels = ['KUKA contact', 'UCI LP1', 'UCI LP4', 'UR3 protective stop', 'UCI LP5', 'UCI LP3', 'UR3 grip lost', 'AURSAD screw', 'Handover outcome', 'UCI LP2', 'voraus-AD (unseen)'];
  const vals = [0.989, 0.968, 0.948, 0.756, 0.733, 0.667, 0.597, 0.494, 0.487, 0.486, 0.300];
  s.addChart(pres.charts.BAR, [{ name: 'Macro F1', labels, values: vals }], { x: 0.6, y: 1.3, w: 7.4, h: 5.2, barDir: 'bar', catAxisOrientation: 'maxMin',
    chartColors: [HEX.accent2], showValue: true, dataLabelPosition: 'outEnd', dataLabelFormatCode: '0.000', dataLabelFontSize: 11, dataLabelColor: HEX.dk1,
    valAxisMinVal: 0, valAxisMaxVal: 1.1, valAxisMajorUnit: 0.2, valAxisLabelFormatCode: '0.0', valGridLine: { color: 'E1E6EB', size: 0.5 }, catGridLine: { style: 'none' },
    catAxisLabelColor: HEX.dk1, valAxisLabelColor: HEX.accent5, catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, catAxisLabelFontFace: '+mn-lt', valAxisLabelFontFace: '+mn-lt', dataLabelFontFace: '+mn-lt',
    showLegend: false, showTitle: true, title: 'Served classifiers (UCI: nested CV; others: held-out test)', titleFontSize: 13, titleColor: HEX.dk2, titleFontFace: '+mn-lt' });
  [['0.975 → 0.300', 'voraus-AD when recording settings are held out'], ['−0.15 to −0.40', 'Handover macro F1 change when moved to the other robot (all CIs below 0)'], ['0.067 – 0.612', 'ME-AD ROC-AUC on unseen operations']].forEach(([n, l], i) => {
    const y = 1.4 + i * 1.7; card(s, 8.3, y, 4.4, 1.5, C.background2, 'stat ' + (i + 1));
    text(s, n, { x: 8.55, y: y + 0.15, w: 4.0, h: 0.65, fontSize: 30, bold: true, color: C.accent4, fontFace: THEME.headFontFace }); text(s, l, { x: 8.55, y: y + 0.82, w: 4.0, h: 0.6, fontSize: 13 }); });
  caption(s, 'Handover: 148 test trials, macro F1 0.487 (95% CI 0.402–0.565), accuracy 0.500. Every served classifier beats its majority baseline.', 6.55);
  s.addNotes(NOTES[13]);

  // 14 Dashboard
  s = add('CONTENT', 'System'); T(s, 'Dashboard and system demonstration');
  fitImg(s, DASH, 1080 / 910, 0.6, 1.3, 6.2, 5.2, 'Dashboard screenshot: UCI LP1 sample LP1_000 classified as normal');
  text(s, [{ text: 'Streamlit app, 15 pages, runs locally', options: { bullet: true, breakLine: true } },
    { text: 'Inputs: demo sample, stored record, CSV upload, manual entry', options: { bullet: true, breakLine: true } },
    { text: 'Statuses: NORMAL, ABNORMAL, WARNING, UNSUPPORTED INPUT, MODEL UNAVAILABLE, NOT EVALUATED', options: { bullet: true, breakLine: true } },
    { text: 'Invalid files are rejected with a reason, never predicted', options: { bullet: true, breakLine: true } },
    { text: 'Reports export as CSV, TXT and PDF; history as CSV', options: { bullet: true, breakLine: true } },
    { text: '577 tests and 33/33 browser checks (Phase 10, Linux); 22 more in Phase 11, 11 in Phase 13', options: { bullet: true } }], { x: 7.1, y: 1.45, w: 5.6, h: 4.9, fontSize: 16, paraSpaceAfter: 10 });
  caption(s, 'Screenshot from the Phase 10 browser validation. A training record only demonstrates the output; it is not evidence of accuracy.', 6.6);
  s.addNotes(NOTES[14]);

  // 15 XAI and anomaly
  s = add('CONTENT', 'Results'); T(s, 'Explainability and anomaly detection');
  text(s, 'Top signal per task (permutation importance)', { x: 0.6, y: 1.35, w: 6, h: 0.4, fontSize: 17, bold: true, color: C.text2 });
  const xr = [['AURSAD', 'TCP force', '0.287'], ['Handover', 'Torque magnitude', '0.194'], ['voraus-AD', 'Supply voltage', '0.186'], ['UR3 grip lost', 'Current J1', '0.154'], ['UCI LP2', 'Lateral force mean', '0.160'], ['KUKA', 'Joint 4 torque', '0.132']];
  s.addTable([['Task', 'Signal', 'Macro F1 drop'].map(t => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text2 } } }))].concat(xr.map((r, i) => r.map(t => ({ text: t, options: { fill: { color: i % 2 ? C.background1 : C.background2 } } })))),
    { x: 0.6, y: 1.85, w: 6.0, colW: [2.0, 2.4, 1.6], fontSize: 14, color: C.text1, border: { type: 'solid', pt: 0.5, color: 'D5DCE3' }, rowH: 0.52, valign: 'middle' });
  text(s, 'Importance shows what the model depends on, not the physical cause. Methods not computed are labelled NOT EVALUATED.', { x: 0.6, y: 5.6, w: 6.0, h: 0.8, fontSize: 13, color: C.accent5, italic: true });
  text(s, 'Isolation Forest, ROC-AUC on test data', { x: 7.0, y: 1.35, w: 5.7, h: 0.4, fontSize: 17, bold: true, color: C.text2 });
  s.addChart(pres.charts.BAR, [{ name: 'ROC-AUC', labels: ['UCI LP1', 'UCI LP4', 'UCI LP2', 'UCI LP5', 'ME-AD task 1', 'ME-AD task 7', 'voraus-AD', 'ME-AD task 3', 'AURSAD', 'UR3 abnormal'], values: [1.000, 0.998, 0.990, 0.984, 1.000, 0.822, 0.720, 0.719, 0.660, 0.583] }],
    { x: 7.0, y: 1.8, w: 5.7, h: 4.3, barDir: 'bar', catAxisOrientation: 'maxMin', chartColors: [HEX.accent3], showValue: true, dataLabelPosition: 'outEnd', dataLabelFormatCode: '0.000', dataLabelFontSize: 11, dataLabelColor: HEX.dk1,
      valAxisMinVal: 0, valAxisMaxVal: 1.15, valAxisMajorUnit: 0.25, valAxisLabelFormatCode: '0.00', valGridLine: { color: 'E1E6EB', size: 0.5 }, catGridLine: { style: 'none' }, catAxisLabelColor: HEX.dk1, valAxisLabelColor: HEX.accent5,
      catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, catAxisLabelFontFace: '+mn-lt', valAxisLabelFontFace: '+mn-lt', dataLabelFontFace: '+mn-lt', showLegend: false });
  text(s, 'UCI values are out-of-fold. Unseen ME-AD operations (tasks 2, 4, 5, 6) fail: 0.067–0.612, not served.', { x: 7.0, y: 6.1, w: 5.7, h: 0.4, fontSize: 12, color: C.accent5, italic: true });
  s.addNotes(NOTES[15]);

  // 16 Phase 11 - cross-robot learning curve
  s = add('CONTENT', 'Phase 11 extensions'); T(s, 'Extension 1: how many trials does a new robot need?');
  fitImg(s, F11 + 'fig15_cross_robot_learning_curve.png', 2125 / 782, 0.6, 1.3, 12.1, 4.3, 'Cross-robot learning curves, Handover');
  [['0.134 → 0.492', 'HSR → Kinova with 32 labelled Kinova trials (within-Kinova model: 0.529)'], ['0.237', 'Best result with no Kinova labels (CORAL); still far below 0.529'], ['0.457', 'Kinova → HSR with only 8 HSR trials (within-HSR: 0.518)']].forEach(([n, l], i) => {
    const x = 0.6 + i * 4.1; card(s, x, 5.7, 3.8, 1.15, C.background2, 'stat p11a ' + (i + 1));
    text(s, n, { x: x + 0.2, y: 5.78, w: 3.4, h: 0.5, fontSize: 24, bold: true, color: C.accent3, fontFace: THEME.headFontFace }); text(s, l, { x: x + 0.2, y: 6.28, w: 3.45, h: 0.55, fontSize: 12 }); });
  s.addNotes(NOTES[16]);

  // 17 Phase 11 - raw-signal models and calibration
  s = add('CONTENT', 'Phase 11 extensions'); T(s, 'Extension 2: raw-signal models and honest confidence');
  fitImg(s, F11 + 'fig17_calibration_conformal.png', 2125 / 782, 0.6, 1.3, 8.0, 3.2, 'Calibration error and worst-class coverage');
  card(s, 8.9, 1.35, 3.8, 2.4, C.background2, 'rocket card');
  text(s, 'MiniRocket / MultiRocket on UCI', { x: 9.15, y: 1.5, w: 3.3, h: 0.4, fontSize: 15, bold: true, color: C.text2 });
  text(s, [{ text: 'No gain over physics features', options: { bullet: true, breakLine: true } }, { text: 'LP3: −0.22 (only result significant after correction)', options: { bullet: true, breakLine: true } }, { text: 'Only LP2 +0.05, not significant', options: { bullet: true } }],
    { x: 9.15, y: 2.0, w: 3.3, h: 1.6, fontSize: 14, paraSpaceAfter: 8 });
  fitImg(s, HAND, 1040 / 342, 0.6, 4.65, 8.0, 2.3, 'Dashboard: Handover prediction marked AMBIGUOUS');
  text(s, [{ text: 'Temperature scaling: ', options: { bold: true } }, { text: 'calibration error down for 5 of 6 models, 4 significantly (Handover 0.24 → 0.09).', options: { breakLine: true } },
    { text: 'Class-conditional sets: ', options: { bold: true } }, { text: 'rare-failure coverage 5.5% → 67% (grip lost).', options: { breakLine: true } },
    { text: 'Under shift (voraus-AD) sets grow to most classes: the model says it does not know.', options: {} }], { x: 8.9, y: 4.65, w: 3.8, h: 2.3, fontSize: 13 });
  s.addNotes(NOTES[17]);

  // 18 Phase 11 - replay and percentile
  s = add('CONTENT', 'Phase 11 extensions'); T(s, 'Extension 3: recorded replay and event-level results');
  fitImg(s, REPLAY, 1040 / 610, 0.6, 1.3, 6.6, 4.0, 'Recorded Replay page timeline');
  text(s, 'Replay of recorded UR3 cycles (about 1 row per second). Not live monitoring.', { x: 0.6, y: 5.45, w: 6.6, h: 0.4, fontSize: 12, italic: true, color: C.accent5 });
  const ev = [['Event type (test cycles)', 'Recall', 'False alarms / h'], ['Protective stop', '72.5%', '5.7'], ['Grip lost', '25%', '6.5'], ['Abnormal state (detector)', '20%', '67']];
  s.addTable(ev.map((r, i) => r.map(t => ({ text: t, options: i === 0 ? { bold: true, color: C.background1, fill: { color: C.text2 } } : { fill: { color: i % 2 ? C.background2 : C.background1 } } }))),
    { x: 7.6, y: 1.4, w: 5.1, colW: [2.6, 1.0, 1.5], fontSize: 14, color: C.text1, border: { type: 'solid', pt: 0.5, color: 'D5DCE3' }, rowH: 0.5, valign: 'middle' });
  text(s, [{ text: 'Anomaly-score percentile: ', options: { bold: true } }, { text: 'every detector score is ranked against held-out normal recordings (threshold = 95th percentile). A rank, not damage; proposed to replace the UCI-only severity index.', options: {} }],
    { x: 7.6, y: 3.9, w: 5.1, h: 1.8, fontSize: 14 });
  s.addNotes(NOTES[18]);

  // 19 Phase 11 - commissioning data
  s = add('CONTENT', 'Phase 11 extensions'); T(s, 'Extension 4: commissioning data for new conditions');
  fitImg(s, F11 + 'fig19_fewshot_shift.png', 2125 / 782, 0.6, 1.3, 12.1, 4.3, 'Few-shot data from new settings and operations');
  [['0.300 → 0.763', 'voraus-AD with 50 labelled samples from the new settings'], ['0.162 → 0.705', 'ME-AD task 6 with 2 healthy cycles of the new operation, no fault labels'], ['0.75–1.00', 'All 4 unseen ME-AD operations with 10 healthy cycles (part may be drift)']].forEach(([n, l], i) => {
    const x = 0.6 + i * 4.1; card(s, x, 5.7, 3.8, 1.15, C.background2, 'stat p11d ' + (i + 1));
    text(s, n, { x: x + 0.2, y: 5.78, w: 3.4, h: 0.5, fontSize: 24, bold: true, color: C.accent3, fontFace: THEME.headFontFace }); text(s, l, { x: x + 0.2, y: 6.28, w: 3.45, h: 0.55, fontSize: 12 }); });
  s.addNotes(NOTES[19]);

  // 20 Phase 13 - features and ensembles
  s = add('CONTENT', 'Phase 13 strengthening'); T(s, 'Phase 13: more features and ensembles did not help');
  fitImg(s, F13 + 'fig20_feature_families.png', 2125 / 748, 0.6, 1.3, 12.1, 4.25, 'Change in UCI macro F1 from new feature families');
  [['0 of 10', 'UCI tests significant after Holm with 81 extra features (fixed classifier, Phase 5 folds)'], ['0 of 6', 'Ensemble vs served model tests significant after Holm (test partitions)'], ['−0.03 to +0.04', 'Ensemble effect range; served models are not replaced']].forEach(([n, l], i) => {
    const x = 0.6 + i * 4.1; card(s, x, 5.7, 3.8, 1.15, C.background2, 'stat p13a ' + (i + 1));
    text(s, n, { x: x + 0.2, y: 5.78, w: 3.4, h: 0.5, fontSize: 24, bold: true, color: C.accent3, fontFace: THEME.headFontFace }); text(s, l, { x: x + 0.2, y: 6.28, w: 3.45, h: 0.55, fontSize: 12 }); });
  s.addNotes(NOTES[20]);

  // 21 Phase 13 - robustness
  s = add('CONTENT', 'Phase 13 strengthening'); T(s, 'Phase 13: stress-testing the served models');
  fitImg(s, F13 + 'fig21_ensembles_robustness.png', 2125 / 782, 0.6, 1.3, 12.1, 4.3, 'Ensembles and simulated input noise');
  [['−24%', 'UR3 protective stop at noise 0.1 sd; near majority baseline by 0.5 sd'], ['84–98%', 'Macro F1 kept by the other five models at noise 0.25 sd'], ['0.272', 'Worst single-signal loss: AURSAD TCP force axis 2 (median ≤ 0.014)']].forEach(([n, l], i) => {
    const x = 0.6 + i * 4.1; card(s, x, 5.7, 3.8, 1.15, C.background2, 'stat p13b ' + (i + 1));
    text(s, n, { x: x + 0.2, y: 5.78, w: 3.4, h: 0.5, fontSize: 24, bold: true, color: C.accent4, fontFace: THEME.headFontFace }); text(s, l, { x: x + 0.2, y: 6.28, w: 3.45, h: 0.55, fontSize: 12 }); });
  s.addNotes(NOTES[21]);

  // 22 Limitations
  s = add('CONTENT', 'Conclusion'); T(s, 'Limitations');
  [['clock', 'No prognosis', 'Recordings contain completed or detected failures; no data support forecasting or remaining useful life.'],
    ['plug', 'Offline only', 'Recorded files only; no live robot connection or streaming.'],
    ['exchange', 'No zero-label transfer', 'Without target labels, Handover models lose 0.15–0.40; about 32 labelled trials recover most of it.'],
    ['ruler', 'Experimental severity', 'UCI-only index from uncalibrated counts; not physical damage.'],
    ['warn', 'Modest scores on hard tasks', 'Handover 0.487, voraus-AD unseen 0.300, AURSAD 0.494.'],
    ['chart', 'Data limits', 'Small UCI tasks (LP2: 47 records); calibration only for 6 models; no KUKA session IDs.']].forEach(([k, h, b], i) => {
    const x = 0.6 + (i % 2) * 6.15, y = 1.45 + Math.floor(i / 2) * 1.7; iconCircle(s, k, x, y + 0.1, 0.7);
    text(s, h, { x: x + 0.95, y: y + 0.05, w: 4.9, h: 0.4, fontSize: 18, bold: true, color: C.text2 }); text(s, b, { x: x + 0.95, y: y + 0.5, w: 4.9, h: 1.0, fontSize: 15 }); });
  s.addNotes(NOTES[22]);

  // 23 Conclusion
  s = add('DARK', 'Conclusion');
  s.addText('Conclusion: evaluation design changed the conclusions more than the choice of algorithm', { placeholder: 'title' });
  s.addText([{ text: 'Standard ML diagnoses recorded failures well when failure signatures are strong and conditions match training (KUKA 0.989, UCI LP1 0.968).', options: { bullet: true, breakLine: true } },
    { text: 'Performance drops sharply when settings, operations or robots change (voraus-AD 0.300; cross-robot losses).', options: { bullet: true, breakLine: true } },
    { text: 'Phase 11: a few target-robot trials, a short commissioning sample, calibrated class-conditional sets and event replay helped more than exotic models.', options: { bullet: true, breakLine: true } },
    { text: 'Phase 13: 81 extra features and ensembles gave no significant gain; one served model is fragile to input noise.', options: { bullet: true } }], { placeholder: 'body' });
  s.addText('Thank you. Questions?', { x: 0.8, y: 6.35, w: 11.7, h: 0.5, fontSize: 22, bold: true, color: C.accent1, isTextBox: true, margin: 0, fontFace: THEME.headFontFace });
  s.addNotes(NOTES[23]);

  // 24 Future work
  s = add('CONTENT', 'Conclusion'); T(s, 'Future work');
  [['road', 'Zero-label adaptation', 'Methods beyond CORAL, tested on more robot pairs'], ['wave', 'Long recordings', 'Raw-signal models on Handover and voraus-AD recordings'],
    ['ruler', 'Cleaner calibration', 'Calibration data kept apart from model selection; shift-aware conformal'], ['clock', 'Run-to-failure data', 'Needed before any forecasting or RUL can be attempted'],
    ['plug', 'Live integration', 'Connect to a real robot only after the above are validated'], ['layers', 'Shared taxonomy', 'One failure set recorded on several robots']].forEach(([k, h, b], i) => {
    const x = 0.6 + (i % 3) * 4.1, y = 1.5 + Math.floor(i / 3) * 2.15; card(s, x, y, 3.8, 1.9, C.background2, 'future ' + (i + 1)); iconCircle(s, k, x + 0.25, y + 0.25, 0.6);
    text(s, h, { x: x + 1.0, y: y + 0.3, w: 2.65, h: 0.5, fontSize: 18, bold: true, color: C.text2 }); text(s, b, { x: x + 0.25, y: y + 0.95, w: 3.35, h: 0.85, fontSize: 14 }); });
  text(s, 'Thank you. Questions?', { x: 0.6, y: 6.0, w: 12.1, h: 0.55, fontSize: 24, bold: true, color: C.accent1, align: 'center', fontFace: THEME.headFontFace });
  s.addNotes(NOTES[24]);

  await pres.writeFile({ fileName: '/home/claude/deck/final_presentation_15_slides.pptx' });
  await applyTheme('/home/claude/deck/final_presentation_15_slides.pptx', THEME);
  console.log('written');
})();
