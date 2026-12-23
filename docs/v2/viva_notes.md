# Viva notes and contribution statement

## Before the viva

- The course asks every member to take part, so each of you should be able to explain every slide, not only your own.
- Open the demo once before you start: https://abdu11ah11-code.github.io/FetalGuard-AI-v2/#/read
- Demo order: birth 1373 (ask the examiner for an opinion, then press "Show the outcome"), birth 1351 (the page refuses to score a poor signal), birth 2008 (a Caesarean where the last 24 minutes are empty).

## The project in four sentences

We compared machine learning algorithms on three public sets of fetal heart rate data. LightGBM was best on ready-made features and a neural network was best on many raw signals. Our first result for predicting oxygen shortage was 0.829, but it fell to 0.799 when we chose the models fairly. Part of the rest came from recognising Caesarean births, so we moved the input window, which removed that shortcut and left an honest score of about 0.7.

## Questions you should expect

**Why is your UCI accuracy (93.9%) lower than papers that report 99%?**
The 2,126 rows are pieces of 352 exams. A random split puts pieces of one exam in both training and test data. We keep each exam on one side. With the same XGBoost settings, the row split gave macro-F1 0.922 and the exam split 0.858.

**Why did LightGBM win on UCI?**
The features have different scales and work together. Trees handle limits and combinations directly. It also had the best cross-validation score, so we would have chosen it without the test set.

**Why does a neural network win on JNU-CTG but not clearly on CTU-UHB?**
JNU-CTG gave 16,615 training recordings, CTU-UHB only 441, with 32 acidaemic babies. Networks need many examples.

**What is ROC-AUC?**
Take one sick and one healthy baby at random. AUC is the chance that the model gives the sick baby the higher score. 0.5 is guessing and 1.0 is perfect.

**What is the shortcut?**
Before a Caesarean the monitor comes off, but the file keeps running. Monitoring stops a median of 17.9 minutes before the end of a Caesarean file and 19 seconds before the end of a vaginal one. Caesareans hold 15 of the 40 acidaemic babies in only 46 births. So an empty end of the file points to a sick baby without any heart rate being read.

**How did you prove it?**
Among healthy babies only, the acidaemia scores still told Caesarean from vaginal births (AUC 0.62 to 0.89). After we retrained four models on the new window, this fell to 0.41 to 0.58.

**What is your improvement, if the score went down?**
The 30-minute window now ends when monitoring stopped. The score fell because the model lost a clue that has nothing to do with the baby. The course accepts a well-explained negative result, and this one tells others how to use the database correctly.

**Is the drop in AUC statistically significant?**
Not for any single model. The largest is 0.094 with p = 0.07. With 40 sick babies the test has little power. The drop in Caesarean detection is significant for all four models (p < 0.001).

**What does p = 0.18 mean here?**
If the two models were equally good, a difference at least this large would appear in about 18 of 100 repeats. We cannot claim that the ensemble is better than XGBoost.

**Why did you not use SMOTE?**
We tried it. On UCI, cross-validated balanced accuracy was 0.848 with SMOTE and 0.888 with class weights.

**What is self-supervised learning (SimCLR)?**
The network sees two altered copies of the same recording and learns that they belong together. It needs no labels. We trained it on JNU-CTG and then used it on CTU-UHB.

**What is conformal prediction?**
The model may answer with one class or with several, which means "unsure". We choose how often the true class must be included, for example 90%. At that level it gave one answer for 96% of UCI segments but only 52% of births.

**Can a hospital use this?**
No. It has 40 sick babies from one hospital, no test in another hospital and no clinical study. At a 15% false-alarm rate it finds 26 of 40, and three alarms in four are false.

**The proposal named an MLP. Where is it?**
The first version of the project tested one on UCI. The final comparison uses logistic regression and LightGBM instead, next to SVM, random forest and XGBoost, and the neural networks read the raw signals.

**What did you use AI for?**
Code, analysis and drafting. The paper says so. Be ready to explain any part in your own words.

## Contribution statement (to fill in)

Write one or two sentences each about what you did yourself. Nobody else can fill this in for you.

| Member | Roll number | Contribution |
|---|---|---|
| Muhammad Abdullah | F2024376336 | |
| Tuba Aftab | F2024376317 | |
| Mohtashim Shahid | F2024376504 | |

Parts of the work to choose from: literature review, data and splits, signal cleaning and features, classical models, neural networks, evaluation and statistics, website, paper, slides.
