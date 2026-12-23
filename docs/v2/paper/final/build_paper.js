// Builds the term paper in IEEE two-column conference format.
//   node docs/v2/paper/final/build_paper.js     (needs the "docx" npm package)
// Every number comes from reports/v2/phase2/final_results.md and reports/v2/phase3/*.md.
const fs = require('fs'), path = require('path')
const { Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, BorderStyle, AlignmentType, SectionType, TabStopType, HeadingLevel, Footer, PageNumber } = require('docx')
const FONT = 'Times New Roman', COL = 4880, HERE = __dirname

const REFS = {
  sisporto: 'D. Ayres-de-Campos, J. Bernardes, A. Garrido, J. Marques-de-Sá, and L. Pereira-Leite, “SisPorto 2.0: A program for automated analysis of cardiotocograms,” J. Matern.-Fetal Med., vol. 9, no. 5, pp. 311–318, 2000.',
  uci: 'D. Campos and J. Bernardes, “Cardiotocography,” UCI Machine Learning Repository, 2000, doi: 10.24432/C51S4N.',
  ctu: 'V. Chudáček et al., “Open access intrapartum CTG database,” BMC Pregnancy Childbirth, vol. 14, art. 16, 2014.',
  jnu: '“JNU-CTG: Jinan University clinical CTG dataset,” version 1.0.0, Zenodo, doi: 10.5281/zenodo.21800730.',
  figo: 'D. Ayres-de-Campos, C. Y. Spong, and E. Chandraharan, “FIGO consensus guidelines on intrapartum fetal monitoring: Cardiotocography,” Int. J. Gynecol. Obstet., vol. 131, no. 1, pp. 13–24, 2015.',
  infant: 'P. Brocklehurst et al., “Computerised interpretation of fetal heart rate during labour (INFANT): A randomised controlled trial,” Lancet, vol. 389, no. 10080, pp. 1719–1729, 2017.',
  scoping: 'J. L. Aeberhard et al., “Artificial intelligence and machine learning in cardiotocography: A scoping review,” Eur. J. Obstet. Gynecol. Reprod. Biol., 2023, doi: 10.1016/j.ejogrb.2022.12.008.',
  hood: 'Z. Hoodbhoy et al., “Use of machine learning algorithms for prediction of fetal risk using cardiotocographic data,” Int. J. Appl. Basic Med. Res., vol. 9, no. 4, pp. 226–230, 2019.',
  nazli: 'I. Nazli, E. Korbeko, S. Dogru, E. Kugu, and O. K. Sahingoz, “Early detection of fetal health conditions using machine learning for classifying imbalanced cardiotocographic data,” Diagnostics, vol. 15, no. 10, art. 1250, 2025.',
  innab: 'N. Innab et al., “Automated approach for fetal and maternal health management using light gradient boosting model with SHAP explainable AI,” Front. Public Health, vol. 12, art. 1462693, 2024.',
  hawrami: 'Z. S. M. Hawrami, M. A. Cengiz, and E. Dünder, “Addressing class imbalance in fetal health classification: Rigorous benchmarking of multi-class resampling methods on cardiotocography data,” Diagnostics, vol. 16, no. 3, art. 485, 2026.',
  petro: 'A. Petrozziello, C. W. G. Redman, A. T. Papageorghiou, I. Jordanov, and A. Georgieva, “Multimodal convolutional neural networks to detect fetal compromise during labor and delivery,” IEEE Access, vol. 7, pp. 112026–112036, 2019.',
  ctgnet: 'J. Ogasawara et al., “Deep neural network-based classification of cardiotocograms outperformed conventional algorithms,” Sci. Rep., vol. 11, art. 13367, 2021.',
  zhao: 'Z. Zhao et al., “DeepFHR: Intelligent prediction of fetal acidemia using fetal heart rate signals based on convolutional neural network,” BMC Med. Inform. Decis. Mak., vol. 19, art. 286, 2019.',
  deep1: 'I. Ben M’Barek, G. Jauvion, J. Vitrou, E. Holmström, M. Koskas, and P.-F. Ceccaldi, “DeepCTG 1.0: An interpretable model to detect fetal hypoxia from cardiotocography data during labor and delivery,” Front. Pediatr., vol. 11, art. 1190441, 2023.',
  deep2: 'I. Ben M’Barek et al., “DeepCTG 2.0: Development and validation of a deep learning model to detect neonatal acidemia from cardiotocography during labor,” Comput. Biol. Med., vol. 184, art. 109448, 2025.',
  fridman: 'N. Fridman and B. Ben Shachar, “A foundation model approach for fetal stress prediction during labor from cardiotocography (CTG) recordings,” arXiv:2601.06149, 2026.',
  prism: 'S. Wong et al., “PRISM-CTG: A foundation model for cardiotocography analysis with multi-view SSL,” arXiv:2605.02917, 2026.',
  geirhos: 'R. Geirhos et al., “Shortcut learning in deep neural networks,” Nat. Mach. Intell., vol. 2, pp. 665–673, 2020.',
  fhrma: 'A. Houzé de l’Aulnoit et al., “Automated fetal heart rate analysis for baseline determination and acceleration/deceleration detection: A comparison of 11 methods versus expert consensus,” Biomed. Signal Process. Control, vol. 49, pp. 113–123, 2019.',
  fhrma2: 'S. Boudet et al., “Fetal heart rate signal dataset for training morphological analysis methods and evaluating them against an expert consensus,” Preprints, 2019, doi: 10.20944/preprints201907.0039.v1.',
  svm: 'C. Cortes and V. Vapnik, “Support-vector networks,” Mach. Learn., vol. 20, no. 3, pp. 273–297, 1995.',
  rf: 'L. Breiman, “Random forests,” Mach. Learn., vol. 45, no. 1, pp. 5–32, 2001.',
  xgb: 'T. Chen and C. Guestrin, “XGBoost: A scalable tree boosting system,” in Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discovery Data Mining, 2016, pp. 785–794.',
  lgbm: 'G. Ke et al., “LightGBM: A highly efficient gradient boosting decision tree,” in Adv. Neural Inf. Process. Syst., vol. 30, 2017.',
  optuna: 'T. Akiba, S. Sano, T. Yanase, T. Ohta, and M. Koyama, “Optuna: A next-generation hyperparameter optimization framework,” in Proc. 25th ACM SIGKDD Int. Conf. Knowl. Discovery Data Mining, 2019, pp. 2623–2631.',
  smote: 'N. V. Chawla, K. W. Bowyer, L. O. Hall, and W. P. Kegelmeyer, “SMOTE: Synthetic minority over-sampling technique,” J. Artif. Intell. Res., vol. 16, pp. 321–357, 2002.',
  simclr: 'T. Chen, S. Kornblith, M. Norouzi, and G. Hinton, “A simple framework for contrastive learning of visual representations,” in Proc. 37th Int. Conf. Mach. Learn., 2020, pp. 1597–1607.',
  delong: 'E. R. DeLong, D. M. DeLong, and D. L. Clarke-Pearson, “Comparing the areas under two or more correlated receiver operating characteristic curves: A nonparametric approach,” Biometrics, vol. 44, no. 3, pp. 837–845, 1988.',
  holm: 'S. Holm, “A simple sequentially rejective multiple test procedure,” Scand. J. Stat., vol. 6, no. 2, pp. 65–70, 1979.',
  conf: 'A. N. Angelopoulos and S. Bates, “Conformal prediction: A gentle introduction,” Found. Trends Mach. Learn., vol. 16, no. 4, pp. 494–591, 2023.',
}
// Order of appearance; [#t:id] and [#f:id] print the number.
const TABLES = ['data', 'nets', 'imb', 'uci', 'conf', 'jnu', 'ctu', 'transfer', 'prior', 'figo', 'outcomes', 'window']
const FIGURES = ['conformal', 'subgroups', 'windows', 'shortcut', 'occlusion', 'demo']
const usedT = [], usedF = []
const PL = (t) => new Paragraph({ children: runs(t), indent: { firstLine: 200 }, spacing: { after: 0, line: 240 } })
const ROMAN = ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX', 'X', 'XI', 'XII']
const order = []
const cite = (keys) => keys.split(',').map((k) => { k = k.trim(); if (!REFS[k]) throw new Error('unknown reference ' + k); if (!order.includes(k)) order.push(k); return `[${order.indexOf(k) + 1}]` }).join(', ')
// [@a,b] = citation, *x* = italic, **x** = bold
function runs(t, base = {}) {
  t = t.replace(/\[@([^\]]+)\]/g, (_, k) => cite(k))
  t = t.replace(/\[#([tf]):(\w+)\]/g, (_, k, id) => { const i = (k === 't' ? TABLES : FIGURES).indexOf(id); if (i < 0) throw new Error('unknown ' + id); return k === 't' ? ROMAN[i] : String(i + 1) })
  return t.split(/(\*\*[^*]+\*\*|\*[^*]+\*)/).filter(Boolean).map((s) => s.startsWith('**') ? new TextRun({ ...base, text: s.slice(2, -2), bold: true })
    : s.startsWith('*') ? new TextRun({ ...base, text: s.slice(1, -1), italics: true }) : new TextRun({ ...base, text: s }))
}
const P = (t) => new Paragraph({ children: runs(t), alignment: AlignmentType.JUSTIFIED, indent: { firstLine: 200 }, spacing: { after: 0, line: 240 } })
let h1 = 0, h2 = 0
const H1 = (t, numbered = true) => { h2 = 0; return new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: (numbered ? ROMAN[h1++] + '. ' : '') + t, smallCaps: true })] }) }
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: `${String.fromCharCode(65 + h2++)}. ${t}`, italics: true })] })
const LI = (t) => new Paragraph({ numbering: { reference: 'num', level: 0, instance: h1 * 10 + h2 }, children: runs(t), alignment: AlignmentType.JUSTIFIED, spacing: { after: 20 } })
const EQ = (t, n) => new Paragraph({ children: [new TextRun({ text: '\t' }), ...runs(t), new TextRun({ text: `\t(${n})` })], tabStops: [{ type: TabStopType.CENTER, position: COL / 2 }, { type: TabStopType.RIGHT, position: COL }], spacing: { before: 80, after: 80 } })
function png(name, alt) {
  const b = fs.readFileSync(path.join(HERE, 'figures', name + '.png')), w = b.readUInt32BE(16), h = b.readUInt32BE(20), px = COL / 15
  return new ImageRun({ type: 'png', data: b, transformation: { width: px, height: px * h / w }, altText: { title: alt, description: alt, name } })
}
const FIG = (name, id, cap) => [
  new Paragraph({ children: [png(name, cap)], keepNext: true, spacing: { before: 140, after: 40 } }),
  new Paragraph({ children: runs(`Fig. ${(usedF.push(id), FIGURES.indexOf(id) + 1)}. ${cap}`, { size: 16 }), alignment: AlignmentType.JUSTIFIED, spacing: { after: 160 } })]
const line = { style: BorderStyle.SINGLE, size: 6, color: '000000' }, none = { style: BorderStyle.NONE, size: 0, color: 'FFFFFF' }
function TABLE(id, title, head, rows, widths, note) {
  const sum = widths.reduce((a, b) => a + b), w = widths.map((v) => Math.floor(v * COL / sum)); w[0] += COL - w.reduce((a, b) => a + b)
  const cell = (t, i, r, last) => new TableCell({
    width: { size: w[i], type: WidthType.DXA }, margins: { top: 16, bottom: 16, left: 40, right: 40 },
    borders: { top: r === 0 ? line : none, bottom: r === 0 || last ? line : none, left: none, right: none },
    children: [new Paragraph({ keepNext: !last || !!note, alignment: i && id !== 'nets' ? AlignmentType.CENTER : AlignmentType.LEFT, children: runs(String(t), { size: 16, ...(r === 0 ? { bold: true } : {}) }) })] })
  const all = [head, ...rows]
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 160 }, children: [new TextRun({ text: `TABLE ${(usedT.push(id), ROMAN[TABLES.indexOf(id)])}`, size: 16 })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { after: 60 }, children: [new TextRun({ text: title, size: 16, smallCaps: true })] }),
    new Table({ width: { size: COL, type: WidthType.DXA }, columnWidths: w, rows: all.map((r, k) => new TableRow({ cantSplit: true, tableHeader: k === 0, children: r.map((t, i) => cell(t, i, k, k === all.length - 1)) })) }),
    new Paragraph({ children: runs(note || '', { size: 15 }), spacing: { before: 30, after: 140 }, alignment: AlignmentType.JUSTIFIED })]
}

const title = 'Reading the Fetus or the Route of Delivery? Leakage- and Shortcut-Aware Machine Learning for Cardiotocography'
const authors = [['Muhammad Abdullah', 'F2024376336'], ['Tuba Aftab', 'F2024376317'], ['Mohtashim Shahid', 'F2024376504']]
const abstract = 'Cardiotocography (CTG) records the fetal heart rate and uterine contractions, and its visual reading varies between clinicians. Many machine learning studies report near-perfect CTG classification, but often with evaluation choices that favour the model. We compare five classical algorithms, four deep networks and transfer learning on three public datasets: UCI (2,126 segments, expert classes), JNU-CTG (20,769 recordings, expert reading) and CTU-UHB (552 births, umbilical cord pH). All splits keep segments of one exam, pregnancy or birth together. LightGBM is best on UCI (balanced accuracy 0.939) and a one-dimensional convolutional network on JNU-CTG (ROC-AUC 0.898). For acidaemia (pH < 7.05) on CTU-UHB, an ensemble of three models first gave ROC-AUC 0.829 and appeared to beat XGBoost (p = 0.007). Choosing its members without the births being scored lowers this to 0.799 (p = 0.18). We then show that part of the remaining score is a shortcut: monitoring stops a median of 17.9 min before the end of Caesarean files, against 19 s for vaginal births, and Caesareans hold 15 of the 40 acidaemic babies. Our improvement moves the input window to the last monitored minute. Retrained models can no longer tell Caesareans apart (AUC 0.41 to 0.58, from 0.77 to 0.90), and their acidaemia AUC settles at 0.68 to 0.73. Conformal prediction adds the option to answer “unsure”. We argue that results on CTU-UHB should be reported within the same route of delivery.'
const body = [
  H1('Introduction'),
  P('During labour a fetus can become short of oxygen. If this lasts, the blood turns acidic, and severe acidaemia is linked to brain injury and death. Cardiotocography (CTG) is the usual way to watch for it. A CTG shows two signals: the fetal heart rate (FHR) in beats per minute (bpm) and uterine contractions (UC). Clinicians judge the baseline, variability, accelerations and decelerations, usually with the FIGO guideline [@figo].'),
  P('Visual reading is not consistent between clinicians, which makes CTG a natural target for machine learning. Published accuracy on the common UCI benchmark now reaches 99% [@innab]. Yet a randomised trial with 47,062 women found that computerised interpretation did not improve outcomes for babies [@infant], and a review of 40 studies found no approach with wide clinical acceptance [@scoping]. One possible reason for this gap is that the reported numbers do not measure what they seem to measure.'),
  P('This paper examines that possibility on three public datasets. We ask four questions:'),
  LI('Which algorithm performs best on each dataset when related recordings never appear in both training and test data?'),
  LI('Do models trained on raw signals, or pre-trained without labels, improve on hand-made features?'),
  LI('How much of the score for predicting acidaemia survives stricter model selection?'),
  LI('Do the acidaemia models read the fetus, or something else in the file?'),
  P('Our contributions are a leakage-safe comparison of nine model families, an audit that lowers our own headline result, the finding that models on the CTU-UHB database partly recognise Caesarean births, and an input window that removes this shortcut. All code, saved predictions and a browser demonstration are public.'),

  H1('Related Work'),
  H2('Expert labels on the UCI dataset'),
  P('The UCI dataset holds 21 features computed by the SisPorto 2.0 program [@sisporto,uci], and most CTG classifiers use it. Hoodbhoy *et al.* compared ten algorithms and found XGBoost best, with about 93% accuracy but much weaker results on the Suspect class [@hood]. Nazli *et al.* reported LightGBM as the best of nine models with 95.7% accuracy and 90.9% balanced accuracy [@nazli]. Innab *et al.* reported 99.9% test accuracy, with a lower 97.9% in cross-validation [@innab]. Hawrami *et al.* showed that the value of resampling depends on the model [@hawrami]. The 2,126 rows of this dataset are segments of a much smaller number of exams, so a random split can place segments of one exam on both sides. We measure the size of this effect in Section III.'),
  H2('Birth outcomes from raw signals'),
  P('Predicting a measured outcome is harder. Petrozziello *et al.* trained a multimodal convolutional network on about 30,000 births and reached AUC 0.77 on their own test set and 0.81 on CTU-UHB [@petro]. CTG-net reached 0.68 on CTU-UHB [@ctgnet]. DeepCTG 1.0 used logistic regression on four features and reached 0.74 on the same database [@deep1], and its deep successor reached 0.74 to 0.83 across centres [@deep2]. A few studies report far higher values, such as 98% accuracy from time-frequency images [@zhao]. Differences in outcome definition and in how recordings are split make such values hard to compare.'),
  P('Recent work uses self-supervised pre-training. Fridman and Ben Shachar pre-trained a transformer on 2,444 hours of unlabelled CTG and reported AUC 0.83 on a CTU-UHB test set and 0.853 on uncomplicated vaginal births [@fridman]. PRISM-CTG combined three pre-training objectives and tested them on seven tasks [@prism].'),
  H2('Shortcut learning'),
  P('A shortcut is a decision rule that works on the benchmark but not for the intended reason [@geirhos]. In medical data, shortcuts often come from how the data were collected. The authors of DeepCTG 1.0 already warned that the selection of the 552 CTU-UHB births, including the few Caesareans, may bias results [@deep1]. We did not find a study that measured how far CTU-UHB models depend on the route of delivery, and we do so here.'),

  H1('Dataset and Methodology'),
  H2('Datasets'),
  P('Table [#t:data] lists the datasets. UCI is the standard benchmark and allows comparison with earlier work. JNU-CTG [@jnu] is the largest of the three and gives enough recordings to train networks on raw signals. CTU-UHB [@ctu] is the only one whose label is a measured outcome: the pH of blood from the umbilical artery. We define acidaemia as pH < 7.05. We treat the expert-label tasks and the outcome task separately, because an expert opinion about a trace is not the same as harm to a baby. In JNU-CTG, asphyxia occurs in 0.75% of recordings labelled Normal and 0.74% of those labelled Abnormal, so that label carries no information about this outcome.'),
  ...TABLE('data', 'Public datasets', ['', 'UCI', 'JNU-CTG', 'CTU-UHB'], [
    ['Records', '2,126 segments', '20,769 recordings', '552 recordings'],
    ['Groups', '352 exams', '12,606 pregnancies', '552 births'],
    ['Setting', 'Portugal', 'China, before labour', 'Czech Republic, labour'],
    ['Input', '21 features', 'FHR and UC, 30 min', 'FHR and UC, up to 90 min'],
    ['Target', 'Normal, Suspect, Pathological', 'Expert Normal or Abnormal', 'Cord pH < 7.05'],
    ['Rarest class', '176 (8.3%)', '9,598 (46.2%)', '40 (7.2%)'],
    ['Test set', '425 segments', '4,154 recordings', '111 (8 acidaemic)'],
  ], [1.05, 1.5, 1.6, 1.6], 'Sources: archive.ics.uci.edu/dataset/193, zenodo.org/records/21800730 and physionet.org/content/ctu-uhb-ctgdb/1.0.0.'),
  H2('Splits without leakage'),
  P('Each dataset was split once, with a fixed seed, into a test set of about 20% and a development set with five cross-validation folds. The splits are stratified by class and grouped, so that no exam, pregnancy or birth appears on both sides. An automatic check runs after every split. Grouping matters: with identical XGBoost settings on UCI, random row splits gave a cross-validated macro-F1 of 0.922, while exam-grouped splits gave 0.858. Pathological recall fell from 0.928 to 0.860. An earlier version of our project, which split by row, reported 96.5% accuracy. We do not compare that figure with the results in this paper.'),
  H2('Signal cleaning and features'),
  P('Raw signals pass through one pipeline. Signals are resampled to 4 Hz. Samples that are missing or outside 50 to 210 bpm are removed, as are jumps of more than 25 bpm until the signal is stable again. Stretches that look like the mother’s heart rate are masked. Gaps of up to 15 s are interpolated, and longer gaps stay missing. Each recording receives a quality score: the share of measured samples plus half the share of interpolated ones.'),
  P('From each cleaned trace we compute 22 features based on the FIGO guideline, such as baseline, variability, short-term variation, and the number, depth and type of decelerations. A further 16 features follow the SisPorto definitions. We checked the event detector against 66 recordings with expert-consensus annotations from the FHRMA dataset [@fhrma,fhrma2]. It reached an F1 score of 0.719 for decelerations and 0.642 for accelerations, better than three classic published methods. Only the method developed on those same recordings scored higher.'),
  H2('Algorithms'),
  P('Five classical algorithms were compared on every dataset. *Logistic regression* gives each feature one weight and serves as the simple baseline. A *support vector machine* (SVM) looks for the boundary with the widest margin between classes, and its RBF kernel allows curved boundaries [@svm]. A *random forest* averages many decision trees, each grown on a random sample of cases and features [@rf]. *XGBoost* [@xgb] and *LightGBM* [@lgbm] build small trees one after another, each correcting the errors of the trees before it. LightGBM grows the most useful leaf first, which makes it fast and flexible.'),
  P('Imputation and scaling were fitted on training folds only. Hyper-parameters were tuned with Optuna [@optuna], with up to 30 trials per model, scored by the mean over the development folds.'),
  P('Four networks with 0.10 to 0.14 million parameters read 30 min of FHR and UC at 1 Hz: a one-dimensional convolutional network (1D CNN), a CNN followed by a recurrent layer (CNN-LSTM), a Transformer on 30-s patches, and a multimodal CNN with separate branches for FHR, UC and signal quality, after [@petro]. They were trained with a class-weighted loss and stopped early on a separate part of the training folds.'),
  ...TABLE('nets', 'Networks for raw signals', ['Network', 'Main parts'], [
    ['1D CNN', 'Five convolution blocks (32 to 128 channels, kernel 7), average and maximum pooling, linear output'],
    ['CNN-LSTM', 'Three convolution blocks, bidirectional LSTM with 64 units per direction over 225 steps'],
    ['Transformer', '60 patches of 30 s, 4 encoder layers with 4 heads, width 64, average pooling'],
    ['Multimodal CNN', 'One convolution branch each for FHR, UC and signal quality, joined before the output'],
  ], [1, 3.2], 'All: AdamW, learning rate 0.001 with one-cycle schedule, batch size 128, at most 40 epochs, early stopping after 8 epochs without gain.'),
  P('For transfer learning, the 1D CNN encoder was pre-trained on the JNU-CTG development recordings with SimCLR [@simclr], which teaches the network that two altered copies of one trace belong together and uses no labels. On CTU-UHB we then either kept the encoder frozen and trained logistic regression on its output (linear probe) or retrained the whole network (fine-tuning).'),
  P('Two ensembles were built from development predictions only: the average rank of the three models with the best cross-validated AUC, and a stacked model.'),
  H2('Class imbalance'),
  P('We compared no weighting, class weights, SMOTE oversampling of the training folds [@smote], and focal loss, all with LightGBM. Class weights were best or joint best on all three datasets and were kept for all models. On CTU-UHB the alarm threshold mattered more than the training strategy: at the default threshold of 0.5, no strategy found more than three of the eight acidaemic test cases, while a threshold chosen on development data found five to eight, at the cost of more false alarms.'),
  ...TABLE('imb', 'Imbalance strategies on UCI (LightGBM, default rule)', ['Strategy', 'CV balanced acc.', 'Test balanced acc.', 'Path. recall', 'Suspect recall'], [
    ['None', '0.834', '0.868', '0.829', '0.780'], ['**Class weights**', '**0.888**', '**0.939**', '**0.914**', '**0.966**'],
    ['SMOTE', '0.848', '0.863', '0.829', '0.831'], ['Focal loss', '0.870', '0.909', '0.857', '0.915'],
  ], [1.3, 1, 1, .9, .9]),
  P('Table [#t:imb] shows the UCI results. SMOTE was the weakest correction. It creates new examples between neighbours, and with few minority cases that are also correlated within exams, such points can fall into the region of another class. JNU-CTG is nearly balanced, and all four strategies gave the same result there (balanced accuracy 0.781 to 0.785).'),
  H2('Evaluation'),
  P('For UCI we report accuracy, macro-averaged F1, balanced accuracy and Pathological recall. For the binary tasks we report the area under the ROC curve (AUC), and sensitivity at fixed false-positive rates. Confidence intervals on UCI and JNU-CTG come from 1,000 bootstrap samples of whole groups.'),
  P('The CTU-UHB test set has only eight acidaemic babies. One baby moved from the top to the bottom of the ranking changes the AUC by 0.125. We therefore pool out-of-sample predictions for all 552 births: cross-validation predictions for the development births and test predictions for the rest. Intervals and paired comparisons use the DeLong method [@delong]. When several models are compared with XGBoost, we also give p-values adjusted by the Holm method [@holm].'),
  P('To measure dependence on the route of delivery, we define the *same-route AUC*. An ordinary AUC is the share of all pairs of one acidaemic and one healthy baby that the model ranks correctly. The same-route AUC keeps only pairs with the same route:'),
  EQ('AUC*ₛ* = Σ*ᵣ* C*ᵣ* / Σ*ᵣ* n*ᵣ*⁺ n*ᵣ*⁻', 1),
  P('where, for route *r*, C*ᵣ* counts correctly ranked pairs (ties count one half) and n*ᵣ*⁺ and n*ᵣ*⁻ are the numbers of acidaemic and healthy babies. A model that only knows the route scores 0.5.'),
  H2('Knowing when not to answer'),
  P('We add class-conditional conformal prediction [@conf]. For a chosen error rate α, the threshold *q* for class *c* is the (1 − α) quantile, with the finite-sample correction, of 1 − *p*(*c*) over development cases of that class. A new case *x* receives the set'),
  EQ('S(*x*) = { *c* : 1 − *p*(*c* | *x*) ≤ *q*(*c*) }.', 2),
  P('A set with one class is a confident answer. A set with several classes means that the case should go to a person. If new cases resemble the calibration cases, each class is covered with probability of at least 1 − α. Our calibration scores come from cross-validation, so we also report the coverage that was observed.'),

  H1('Results and Discussion'),
  H2('Expert labels: UCI and JNU-CTG'),
  P('Table [#t:uci] compares the models on UCI. LightGBM was best or tied for best on every measure and also had the best development score (0.888), so it would have been chosen without the test set. It found 32 of 35 Pathological segments. Boosted trees suit this data because the features have different scales and act together: decelerations, for example, matter more when variability is low. Logistic regression and the SVM reached similar recall for the Suspect class but raised many more false alarms, which lowers their macro-F1. Averaging the three best models did not help (balanced accuracy 0.932).'),
  ...TABLE('uci', 'UCI test results (425 segments, 71 exams)', ['Model', 'Accuracy', 'Macro-F1', 'Balanced acc. (95% CI)', 'Path. recall'], [
    ['Logistic regr.', '0.882', '0.794', '0.859 (0.69–0.93)', '0.743'],
    ['SVM', '0.873', '0.786', '0.858 (0.70–0.93)', '0.800'],
    ['Random forest', '0.885', '0.817', '0.907 (0.84–0.96)', '0.914'],
    ['XGBoost', '0.927', '0.878', '0.908 (0.85–0.96)', '0.857'],
    ['**LightGBM**', '**0.939**', '**0.910**', '**0.939 (0.88–0.98)**', '**0.914**'],
  ], [1.35, .9, .95, 1.85, .85]),
  ...TABLE('conf', 'Confusion matrix of LightGBM on UCI', ['Expert class', 'Pred. Normal', 'Pred. Suspect', 'Pred. Pathological'], [
    ['Normal', '310', '20', '1'], ['Suspect', '2', '57', '0'], ['Pathological', '1', '2', '32'],
  ], [1.3, 1, 1, 1.2]),
  P('Table [#t:conf] shows where the errors fall. Most are Normal segments called Suspect. One Pathological segment was called Normal, which is the most dangerous kind of error.'),
  P('On JNU-CTG (Table [#t:jnu]) all five feature models lie within 0.012 AUC, and logistic regression matches the boosted trees. The limit there is the information in the features, not the algorithm. Networks that read the raw signal do better: the 1D CNN exceeds logistic regression by 0.029 (95% CI 0.022 to 0.036). With 16,615 training recordings it can learn the shape of decelerations and the texture of variability, which 38 summary numbers do not hold.'),
  ...TABLE('jnu', 'JNU-CTG test results (4,154 recordings)', ['Model', 'ROC-AUC (95% CI)', 'Accuracy', 'Recall', 'F1'], [
    ['Logistic regr.', '0.869 (0.858–0.880)', '0.783', '0.721', '0.781'],
    ['SVM', '0.870 (0.859–0.880)', '0.783', '0.751', '0.788'],
    ['Random forest', '0.858 (0.847–0.870)', '0.770', '0.722', '0.771'],
    ['XGBoost', '0.864 (0.853–0.876)', '0.779', '0.761', '0.787'],
    ['LightGBM', '0.866 (0.855–0.877)', '0.778', '0.739', '0.782'],
    ['**1D CNN**', '**0.898 (0.888–0.907)**', '**0.813**', '**0.786**', '**0.819**'],
    ['CNN-LSTM', '0.895 (0.884–0.904)', '0.808', '0.770', '0.812'],
    ['Transformer', '0.879 (0.868–0.890)', '0.795', '0.776', '0.803'],
    ['Multimodal CNN', '0.897 (0.887–0.906)', '0.803', '0.759', '0.806'],
  ], [1.35, 1.85, .85, .8, .75]),
  H2('Birth outcome: CTU-UHB'),
  P('Table [#t:ctu] gives the results for acidaemia. The scores are lower and the intervals wide. The SimCLR linear probe is the best single model (0.810). Its lead over XGBoost is not significant (p = 0.14). Fine-tuning the same encoder was worse (0.745), as expected when 32 positive examples must adjust a whole network. Networks trained from scratch did not reliably beat boosted trees with so few births.'),
  ...TABLE('ctu', 'CTU-UHB: acidaemia, 552 births, 40 positive', ['Model', 'ROC-AUC (95% CI)', 'Diff. vs XGBoost', 'p', 'Holm p'], [
    ['Logistic regr.', '0.635 (0.54–0.73)', '−0.118', '0.02', '0.25'],
    ['SVM', '0.695 (0.62–0.77)', '−0.057', '0.15', '1.00'],
    ['Random forest', '0.731 (0.65–0.81)', '−0.021', '0.43', '1.00'],
    ['LightGBM', '0.751 (0.67–0.83)', '−0.001', '0.96', '1.00'],
    ['XGBoost', '0.753 (0.68–0.83)', 'reference', '', ''],
    ['1D CNN', '0.674 (0.59–0.76)', '−0.078', '0.08', '0.84'],
    ['Multimodal CNN', '0.695 (0.61–0.78)', '−0.057', '0.28', '1.00'],
    ['CNN-LSTM', '0.747 (0.67–0.82)', '−0.006', '0.89', '1.00'],
    ['Transformer', '0.767 (0.68–0.85)', '+0.014', '0.75', '1.00'],
    ['SimCLR fine-tuned', '0.745 (0.66–0.83)', '−0.007', '0.88', '1.00'],
    ['SimCLR probe', '0.810 (0.74–0.88)', '+0.057', '0.14', '1.00'],
    ['Stacked, all', '0.799 (0.72–0.88)', '+0.046', '0.11', '1.00'],
    ['**Top 3, fixed**', '**0.829 (0.76–0.90)**', '**+0.076**', '**0.007**', '**0.08**'],
    ['**Top 3, re-chosen**', '**0.799 (0.72–0.88)**', '**+0.047**', '**0.18**', '**n/a**'],
  ], [1.45, 1.6, 1.0, .6, .65], 'The Holm adjustment covers the 12 comparisons made in the first evaluation. “Re-chosen” picks the three members again for each scored part, without using that part.'),
  P('Table [#t:transfer] looks at pre-training more closely. The encoder that learned the expert label of JNU-CTG is excellent on JNU-CTG itself, even when the final classifier sees 1% of the labels, but it transfers poorly to acidaemia. The self-supervised encoder shows the opposite pattern. This agrees with the finding that the expert label is unrelated to asphyxia: an encoder trained on it learns what experts look for. Over two pre-training runs and three regularisation strengths, the cross-validated AUC of the SimCLR probe stayed between 0.738 and 0.795, so the result does not depend on one lucky setting.'),
  ...TABLE('transfer', 'Pre-training on JNU-CTG', ['Encoder', 'JNU, all labels', 'JNU, 1% of labels', 'CTU probe', 'CTU fine-tuned'], [
    ['Expert label', '0.894', '0.882', '0.688', '0.564'], ['SimCLR, no labels', '0.849', '0.765', '**0.781**', '0.720'],
  ], [1.4, 1, 1.05, .9, 1], 'ROC-AUC. JNU: test set, frozen encoder. CTU: development cross-validation. The 1D CNN trained from scratch reached 0.664 on CTU.'),
  P('The test set alone would have misled us. On its 111 births the SimCLR probe reached AUC 0.951 and XGBoost 0.850. When all births were scored, they fell to 0.810 and 0.753. We also repeated the whole tuning of the feature models inside each fold of a five-times repeated five-fold cross-validation. XGBoost then averaged 0.712 (standard deviation 0.024 over repeats), and a single fold gave anything from 0.50 to 0.88.'),
  P('The average of the SimCLR probe, the Transformer and XGBoost reached 0.829 and was the only model that seemed clearly better than XGBoost. Two checks weaken that claim. First, the three members were chosen by their development scores, and the development births are part of the 552. When the choice is repeated for each fold without the births being scored, the AUC is 0.799 and the difference is no longer significant (p = 0.18). Second, 12 models had been compared with XGBoost, and after the Holm adjustment the original p-value becomes 0.08. Averaging all 11 models without any selection gives 0.816 (0.75 to 0.89). Combining models probably helps, but the data cannot prove by how much. In the rest of this section, “ensemble” means the re-chosen version.'),
  H2('Comparison with published results'),
  ...TABLE('prior', 'Published AUC values on CTU-UHB', ['Study', 'Method', 'ROC-AUC'], [
    ['CTG-net [@ctgnet]', 'Small CNN', '0.68'], ['DeepCTG 1.0 [@deep1]', 'Logistic regr., 4 features', '0.74'],
    ['Petrozziello [@petro]', 'Multimodal CNN, 30,000 other births', '0.81'], ['Fridman [@fridman]', 'Pre-trained transformer', '0.83'],
    ['This work', 'Ensemble, re-chosen', '0.80'], ['This work', 'Corrected window', '0.68–0.73'],
  ], [1.35, 1.9, .8], 'Outcome definitions differ between studies, so the values are context and not a ranking.'),
  P('Table [#t:prior] places our values beside earlier ones. Our ensemble lies in the published range, but the comparison has clear limits. The studies define a poor outcome differently and score different births. The test set of [@fridman], for example, has 55 births, 11 of them acidaemic, so its interval is much wider than ours. We have not re-run the other models, so we cannot say how much of their scores depends on the route of delivery. The question is worth asking of every study that uses the end of the file.'),
  H2('Comparison with the FIGO rules'),
  P('We applied the FIGO classes as fixed rules to the same 30 min. For 16 births the baseline could not be determined, so 536 remain. The FIGO class separated acidaemic from healthy babies only slightly better than chance (AUC 0.524), while the ensemble reached 0.783 on the same births (difference 0.259, p < 0.001). Table [#t:figo] compares the alarms. The rules flagged 434 of 536 births as Suspicious or worse and caught 28 of 35 acidaemic babies. The ensemble caught 33 with the same number of alarms. A computer rule is stricter than a clinician and has no clinical context, so this comparison is with the written rules and not with doctors. Single measurements, such as the area, number or depth of decelerations, were no better than chance when used alone (AUC 0.44 to 0.51). What the models use is a combination.'),
  ...TABLE('figo', 'Alarms at different settings', ['Rule', 'Births', 'Alarms', 'Caught', 'Specificity'], [
    ['FIGO: Suspicious or worse', '536', '434', '28 of 35', '0.19'], ['Ensemble, same alarms', '536', '434', '33 of 35', '0.20'],
    ['FIGO: Pathological', '536', '10', '3 of 35', '0.99'], ['Ensemble, same alarms', '536', '10', '2 of 35', '0.98'],
    ['Ensemble, 10% FPR', '552', '76', '24 of 40', '0.90'], ['Ensemble, 15% FPR', '552', '103', '26 of 40', '0.85'], ['Ensemble, 30% FPR', '552', '184', '30 of 40', '0.70'],
  ], [1.9, .7, .75, .9, .95], 'FPR: false-positive rate.'),
  P('At a 15% false-positive rate, the ensemble found 26 of 40 acidaemic babies (sensitivity 0.65, 95% CI 0.50 to 0.78). Only one alarm in four was correct. Petrozziello *et al.* reported 53% at that rate on their own, larger test set [@petro]. The populations differ, so the two values should not be ranked.'),
  H2('Other outcomes and calibration'),
  P('Table [#t:outcomes] tests the same ensemble scores, trained for pH < 7.05, against other definitions of a poor outcome. The AUC is similar for metabolic acidosis, the more dangerous form, and falls as the pH limit rises. It is lowest for a low Apgar score, which depends on many things besides oxygen. Studies that use pH < 7.15 or 7.20 are therefore solving a different and, for our models, harder problem.'),
  ...TABLE('outcomes', 'The same scores against other outcomes', ['Outcome', 'Positive', 'ROC-AUC (95% CI)'], [
    ['pH < 7.05', '40', '0.799 (0.72–0.88)'], ['pH < 7.10', '56', '0.771 (0.70–0.84)'], ['pH < 7.15', '105', '0.678 (0.62–0.74)'],
    ['Metabolic acidosis', '18', '0.812 (0.68–0.95)'], ['5-min Apgar < 7', '19', '0.636 (0.53–0.74)'],
  ], [1.6, .8, 1.7], 'Metabolic acidosis: pH < 7.05 and base deficit of at least 12 mmol/L.'),
  P('A useful ranking is not yet a usable risk. Networks trained with a high weight on acidaemic cases predicted an average risk of 0.38 to 0.46 where 7.2% was observed (expected calibration error 0.30 to 0.39). Platt scaling fitted on development predictions brought the error down to 0.01 to 0.04 without changing the AUC. Uncorrected network outputs should not be shown as probabilities.'),
  H2('Expert labels do not transfer to outcomes'),
  P('We trained LightGBM on all UCI segments with the 16 features that can be computed from raw signals. Within UCI these features suffice (balanced accuracy 0.954 on the test exams). Applied to CTU-UHB, the same model reached AUC 0.54 to 0.59 for acidaemia. A model can therefore reproduce expert classes almost perfectly and still say little about the baby’s condition. The two datasets also differ in equipment and stage of pregnancy, which adds to the drop.'),
  H2('Confident and unsure answers'),
  ...FIG('fig3_conformal', 'conformal', 'Share of cases that receive one answer, several possible answers (unsure) or none, for three levels of requested coverage.'),
  P('Fig. [#f:conformal] shows how often the models can commit to one answer. On UCI at 90% requested coverage, 96% of segments received one class, and the observed coverage was 0.94 to 0.98 per class. At 95%, 71% received one class and 99.0% of those were correct. On CTU-UHB the picture changes. At 90% coverage only 52% of births received one answer, and at 95% only 18%. This is a more useful summary of the evidence than one AUC: for most births, 30 min of CTG does not support a confident prediction.'),
  H2('Subgroups'),
  ...FIG('fig4_subgroups', 'subgroups', 'Ensemble AUC for acidaemia in subgroups of CTU-UHB, with the number of acidaemic babies and births.'),
  P('Fig. [#f:subgroups] shows the ensemble in subgroups. With poor signals it reached 0.60 (0.34 to 0.85), so our demonstration refuses to score such recordings. The high value for recordings with a scalp electrode rests on seven acidaemic babies. Most intervals overlap, and we draw no conclusion about gestational age or earlier births. One pattern stands out, however. The AUC is 0.80 for all births but only 0.76 within vaginal births and 0.68 within Caesareans. A mixture that scores higher than each of its parts suggests that the model uses the difference between the parts.'),

  H1('Limitations and Proposed Improvement'),
  H2('The limitation: route of delivery as a shortcut'),
  ...FIG('fig1_windows', 'windows', 'Heart rate of one Caesarean birth in CTU-UHB (record 2008, acidaemic). The usual window (grey) is mostly empty. The proposed window (blue) ends when monitoring stopped.'),
  P('CTU-UHB studies commonly use the last 30 min of each file. Before a Caesarean the monitor is taken off while the mother is moved and prepared, but the file continues. Fig. [#f:windows] shows an example. Monitoring stopped a median of 17.9 min before the end of the 46 Caesarean files, against 19 s for the 506 vaginal births. At the same time, Caesareans hold 15 of the 40 acidaemic babies. An empty final stretch is therefore a strong hint about the label that has nothing to do with the heart rate.'),
  P('The hint is large. The share of missing heart rate, used alone, gives AUC 0.694. Knowing only the route of delivery gives 0.657. This information would not help a clinician, who already knows that a Caesarean has been decided.'),
  ...FIG('fig2_shortcut', 'shortcut', 'Left: AUC for acidaemia over all births and within the same route of delivery. Right: how well each acidaemia score tells Caesarean from vaginal births among healthy babies (0.5 = cannot tell).'),
  P('Fig. [#f:shortcut] shows that every model uses it to some degree. None was trained to recognise a Caesarean, yet among healthy babies their scores separate Caesarean from vaginal births with AUC 0.62 to 0.89. The same-route AUC is lower than the ordinary AUC for all 12 models. The loss is largest for the SVM and the networks trained or fine-tuned on CTU-UHB (0.05 to 0.06) and smallest for the SimCLR probe (0.810 to 0.789). Even models without any signal-quality feature are affected, because missing signal changes the other features.'),
  H2('The improvement: end the window when monitoring stopped'),
  P('We find the last 60-s stretch in which the quality score is at least 0.60 and end the input window there, so the model always receives the last 30 *monitored* minutes. We then retrained four models and one ensemble twice, with the same folds, seeds and hyper-parameters. Only the window differs. The SimCLR probe is not included, because its encoder weights were not kept and the pre-training data were not available for this experiment.'),
  ...TABLE('window', 'Same models retrained on both windows', ['Model', 'Window', 'AUC, all births', 'AUC, same route', 'Detects Caesarean'], [
    ['XGBoost', 'file end', '0.750', '0.734', '0.796'],
    ['', 'monitored', '0.683', '0.685', '0.576'],
    ['LightGBM', 'file end', '0.754', '0.713', '0.770'],
    ['', 'monitored', '0.713', '0.737', '0.505'],
    ['CNN-LSTM', 'file end', '0.762', '0.714', '0.900'],
    ['', 'monitored', '0.721', '0.734', '0.535'],
    ['Transformer', 'file end', '0.782', '0.732', '0.785'],
    ['', 'monitored', '0.688', '0.705', '0.414'],
    ['Transformer + XGBoost', 'file end', '0.810', '0.778', '0.844'],
    ['', 'monitored', '0.731', '0.741', '0.496'],
  ], [1.5, 1, 1, 1, 1.05], '“Detects Caesarean” is the AUC of the acidaemia score for Caesarean versus vaginal birth among healthy babies. The ideal value is 0.5.'),
  P('Table [#t:window] gives the comparison. The improvement does what it was designed to do. The ability to recognise a Caesarean falls from 0.77–0.90 to 0.41–0.58, and the fall is significant for each of the four single models (p < 0.001). The overall AUC falls by 0.04 to 0.09. The largest drop is the Transformer’s (−0.094, 95% CI −0.195 to +0.007, p = 0.07). No single drop is significant with 40 acidaemic babies, but all five have the same direction. The same-route AUC changes in both directions, between −0.05 and +0.02. Judged by the usual AUC, the improvement looks like a loss. We regard it as a correction: the points lost came from the empty end of the file.'),
  P('After the correction, the ordinary and the same-route AUC nearly agree, at 0.68 to 0.74. This is our best estimate of what these models can learn from the CTG of this database, and it is close to the 0.74 of the four-feature DeepCTG 1.0 model [@deep1].'),
  H2('What the corrected model looks at'),
  ...FIG('fig5_occlusion', 'occlusion', 'Mean change of the Transformer’s score when a 2-min stretch of heart rate is replaced by a straight line, by its position before monitoring stopped.'),
  P('We replaced one 2-min stretch of heart rate at a time by a straight line and recorded how the score of the corrected Transformer changed, using only models that had not seen the birth. The last 10 min carry 41% of the total effect, against 34% if every minute counted equally (Fig. [#f:occlusion]). Stretches with a deceleration changed the score more than others in the same recording (0.057 against 0.042 log-odds, median ratio 1.36, Wilcoxon p < 0.001). The model therefore reacts to a pattern that clinicians also use, although no one told it to.'),
  H2('Demonstration'),
  ...FIG('fig6_demo', 'demo', 'The public demonstration on one CTU-UHB recording, with detected decelerations (red), accelerations (green), baseline, signal quality and the influence of each minute.'),
  P('The corrected window is built into a public web page (Fig. [#f:demo]). It opens a recording from CTU-UHB or a CSV file of the user, cleans it, marks events, applies the FIGO rules and gives the rank of the corrected LightGBM score among the 552 births, together with the share of acidaemic babies in that fifth of the scores. It does not score recordings with poor signal. All steps run in the browser, so files are not uploaded. We checked the browser code against the Python code on all 552 recordings. Of 22,080 feature values, 22,078 agreed. The other two come from one recording with two equally deep decelerations, where either choice is valid.'),
  H2('Problems faced'),
  P('The main problems were not in the algorithms. Row-level splitting inflated our earliest results. Early stopping on the fold being scored would have inflated the networks, so a separate part of the training data was used. A test set with eight positive cases ranked the models wrongly. Finally, an unfiltered signal-quality measure alone predicted acidaemia, which led us to look at the end of the files.'),
  H2('Remaining limitations'),
  P('Only 40 of the 552 births were acidaemic, all from one hospital, and the database authors selected the births, so they do not reflect a normal population. Intervals are wide and small differences between models should be ignored. The hyper-parameters were tuned on this database and the window rule was designed on it, so both need testing on another one. The same-route AUC controls for the route of delivery but not for other differences, such as the length of the second stage of labour. UCI has no patient identifier, so two exams of one patient could still be in different sets. The labels of UCI and JNU-CTG are expert opinions. The software is a research prototype and must not guide care.'),
  H2('Further steps'),
  P('Three steps would add the most. The first is to repeat the SimCLR pre-training and test it on the corrected window, because it was the model least affected by the shortcut. The second is to test the fixed models on births from another hospital. The third is to use the hours before the last 30 min, since a slow change over labour cannot be seen in one short window.'),

  H1('Conclusion'),
  P('With exam-grouped splits, LightGBM classified UCI segments with balanced accuracy 0.939, and a 1D CNN on raw signals was best for expert reading on JNU-CTG with AUC 0.898. Predicting acidaemia is a different problem. Our first result of 0.829 fell to 0.799 when model selection was separated from evaluation, and part of the rest came from recognising Caesarean births through missing signal at the end of the file. Ending the window when monitoring stopped removed that shortcut and left an AUC of about 0.7. We recommend that studies on CTU-UHB end the window at the last monitored minute, report the AUC within the same route of delivery, and separate the choice of models from their evaluation. A lower number that measures the baby is more useful than a higher one that measures the file.'),

  H1('Code, Data and Use of AI', false),
  PL('Code, saved predictions and instructions: github.com/abdu11ah11-code/FetalGuard-AI-v2. Demonstration: abdu11ah11-code.github.io/FetalGuard-AI-v2. It runs the signal pipeline in the browser and gives the same feature values as the Python code. All data are public and anonymised. An AI assistant (Claude, Anthropic) was used to write code, run analyses and draft text. The authors are responsible for checking the content.'),
]
const refs = () => [H1('References', false), ...order.map((k, i) => new Paragraph({ children: [new TextRun({ text: `[${i + 1}]\t${REFS[k]}`, size: 16 })], indent: { left: 360, hanging: 360 }, tabStops: [{ type: TabStopType.LEFT, position: 360 }], alignment: AlignmentType.LEFT, spacing: { after: 30 } }))]

if (usedT.join() !== TABLES.join() || usedF.join() !== FIGURES.join()) throw new Error(`numbering: ${usedT} ${usedF}`)
const unused = Object.keys(REFS).filter((k) => !order.includes(k)); if (unused.length) throw new Error('uncited: ' + unused)
const page = { size: { width: 11906, height: 16838 }, margin: { top: 1080, bottom: 1300, left: 893, right: 893, footer: 600 } }
const noB = { top: none, bottom: none, left: none, right: none }
const footers = { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], size: 16 })] })] }) }
const doc = new Document({
  title, creator: authors.map((a) => a[0]).join(', '),
  styles: {
    default: {
      document: { run: { font: FONT, size: 20 } },
      heading1: { run: { font: FONT, size: 20, color: '000000' }, paragraph: { alignment: AlignmentType.CENTER, spacing: { before: 200, after: 80 }, keepNext: true } },
      heading2: { run: { font: FONT, size: 20, color: '000000' }, paragraph: { spacing: { before: 140, after: 60 }, keepNext: true } },
    },
  },
  numbering: { config: [{ reference: 'num', levels: [{ level: 0, format: 'decimal', text: '%1)', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 440, hanging: 280 } } } }] }] },
  sections: [
    {
      properties: { page }, footers, children: [
        new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 }, children: [new TextRun({ text: title, size: 44 })] }),
        new Table({ width: { size: 10119, type: WidthType.DXA }, columnWidths: [3373, 3373, 3373], borders: { ...noB, insideHorizontal: none, insideVertical: none }, rows: [new TableRow({ children: authors.map(([n, id]) => new TableCell({ width: { size: 3373, type: WidthType.DXA }, borders: noB, children: [[n, 22], ['University of Management and Technology', 18], ['Lahore, Pakistan', 18], [id, 18]].map(([t, size]) => new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: t, size })] })) })) })] }),
        new Paragraph({ spacing: { after: 160 }, children: [] }),
      ],
    },
    {
      properties: { type: SectionType.CONTINUOUS, page, column: { count: 2, space: 360 } }, footers, children: [
        new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 100 }, children: [new TextRun({ text: 'Abstract', bold: true, italics: true, size: 18 }), new TextRun({ text: '. ' + abstract, bold: true, size: 18 })] }),
        new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 100 }, children: [new TextRun({ text: 'Keywords', bold: true, italics: true, size: 18 }), new TextRun({ text: ': cardiotocography, fetal acidaemia, shortcut learning, data leakage, gradient boosting, self-supervised learning, conformal prediction', bold: true, size: 18 })] }),
        ...body, ...refs(),
      ],
    },
  ],
})
Packer.toBuffer(doc).then((b) => fs.writeFileSync(path.join(HERE, 'FetalGuard_IEEE_paper.docx'), b))
