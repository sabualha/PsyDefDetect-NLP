# PsyDefDetect — Context-Aware Detection of Psychological Defense Mechanisms in Emotional Support Conversations Using NLP
 
**Course:** 67-364 Practical Data Science  
**Team:** Deema Al-Khalifa · Haneen Al-Khuzaei · Shahd Abu Alhasan  
**Shared Task:** PsyDefDetect @ BioNLP 2026  
 
---
 
## Overview
 
This project builds a machine learning pipeline to automatically detect and classify psychological defense mechanisms in emotional support conversations. Given a help-seeker's utterance and its surrounding dialogue context, the model predicts one of nine DMRS-based defense labels.
 
Defense mechanisms — such as avoidance, rationalization, and projection — are unconscious coping strategies that shape how people express distress. Because they are rarely stated explicitly and depend heavily on conversational context, detecting them is a significantly harder problem than standard sentiment or emotion classification.
 
The work is divided into two parts:
 
- **Part 1 — Data Analysis:** exploratory analysis, data quality checks, and feature investigation
- **Part 2 — Modeling & Evaluation:** baseline, model training, hyperparameter tuning, evaluation, and error analysis
---
 
## Dataset
 
**Name:** PSYDEFCONV  
**Source:** [PsyDefDetect @ BioNLP 2026 on Codabench](https://www.codabench.org/competitions/12124/)  
**Origin:** Derived from the ESConv (Emotional Support Conversation) corpus, annotated using the Defense Mechanism Rating Scales (DMRS) framework.
 
| Split | Samples |
|---|---|
| Training (labeled) | 1,864 |
| Validation (held-out 20%) | 373 |
| Test (unlabeled, competition) | withheld |
 
### Defense Labels
 
| Label | Class Name |
|---|---|
| 0 | No Defense |
| 1 | Disavowal Level |
| 2 | Major Image-Distorting |
| 3 | Action Level |
| 4 | Minor Image-Distorting |
| 5 | Neurotic Level |
| 6 | Obsessional Level |
| 7 | High-Adaptive Level |
| 8 | Needs More Information |
 
> **Note:** The dataset is heavily imbalanced. High-Adaptive Level accounts for ~52% of training samples; Needs More Information accounts for ~1.5%.
 
### Data File
 
Place the dataset zip file at the following path before running the notebook:
 
```
data/input_data.zip
```
 
The notebook extracts `train.json` and `test.json` from this zip automatically.
 
---
 
## Project Structure
 
```
├── psyDefDetect.ipynb        # Main notebook (run all cells top to bottom)
├── data/
│   └── input_data.zip        # Dataset (download from Codabench link above)
├── README.md                 # This file
```
 
---
 
## Notebook Structure
 
### Part 1: Data Analysis
 
| Section | Description |
|---|---|
| Problem Statement | Research question and motivation |
| Project Objective | Goals and scope of the project |
| Dataset Description | Source, dimensions, key variables, and target |
| Context and Domain Understanding | DMRS framework and psychological background |
| Data Loading and Ingestion | Load JSON files, map labels to names |
| Data Inspection | Shape, types, distributions, summary statistics |
| Missing Values | Confirmed zero missing values across all columns |
| Duplicate Records | Confirmed zero duplicate records |
| Outliers | IQR-based detection on text_length and dialogue_length |
| Incorrect Data Types | Type validation across all columns |
| Inconsistent Labels | Label consistency check against defined mapping |
| Feature Transformations | text_length, dialogue_length, clean_text |
| Univariate Analysis | Distributions of utterance and dialogue length |
| Target Variable Distribution | Class imbalance visualisation |
| Bivariate Analysis | Feature relationships with defense label |
| Statistical Validation | Kruskal-Wallis test for feature differences across classes |
| Textual Analysis — Frequent Words | Top words per class after stopword removal |
| Textual Analysis — N-gram Patterns | TF-IDF-based bigram analysis per class |
| Multivariate Insights | Interaction between structural features and target |
| Key Insights for Modeling | Summary of EDA findings and modeling implications |
| Challenges and Limitations | Class imbalance, dataset size, context representation |
 
### Part 2: Modeling & Evaluation
 
| Section | Description |
|---|---|
| Data Preparation for Training | Feature engineering, splitting strategy, scaling decisions |
| Imbalance Strategies | Random oversampling, undersampling, and class weighting compared |
| Baseline Model | Majority-class predictor — performance floor |
| Model 1: Multinomial Naive Bayes | Justification, GridSearchCV tuning, evaluation |
| Model 2: Logistic Regression | Justification, GridSearchCV tuning, evaluation |
| Model 3: Linear SVM | Justification, GridSearchCV tuning, evaluation |
| Model 4: Ensemble (LR + SVM) | Hard-voting ensemble, evaluation, comparison to individual models |
| Why Macro F1 Is the Primary Metric | Rationale for metric choice over accuracy |
| TF-IDF Unigram vs Bigram Comparison | Explicit comparison of n-gram configurations |
| Word2Vec vs TF-IDF | Alternative embedding evaluated and compared |
| Model Comparison | Summary table and discussion of all five models including ensemble |
| Error Analysis | Quantified per-class error rates, misclassification destinations, feature importance |
| Improvements and Next Steps | Future directions and deployment considerations |
| Conclusion | Final model selection, performance summary |
| Limitations | Model and analysis limitations |
 
---
 
## Dependencies
 
Install all required packages with:
 
```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy gensim imbalanced-learn
```
 
### Full dependency list
 
| Package | Purpose |
|---|---|
| `pandas` | Data loading and manipulation |
| `numpy` | Numerical operations |
| `matplotlib` | Plotting and visualisation |
| `seaborn` | Statistical visualisation (confusion matrices) |
| `scikit-learn` | TF-IDF, all classifiers, Pipeline, GridSearchCV, metrics |
| `scipy` | Kruskal-Wallis statistical test |
| `gensim` | Word2Vec embeddings |
| `imbalanced-learn` | RandomOverSampler and RandomUnderSampler |
| `json`, `zipfile`, `re`, `collections` | Standard library — no install needed |
 
**Python version:** 3.13 (compatible with 3.9+)
 
---
 
## How to Run
 
1. Clone or download this repository
2. Download the dataset from [Codabench](https://www.codabench.org/competitions/12124/) and place the zip file at `data/input_data.zip`
3. Install dependencies (see above)
4. Open `psyDefDetect.ipynb` in Jupyter Notebook or JupyterLab
5. Run all cells **in order from top to bottom** — the notebook is designed to be executed sequentially and later cells depend on variables defined in earlier ones
---
 
## Key Results
 
| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Classes F1 > 0 |
|---|---|---|---|---|---|
| Majority-Class Baseline | 0.520 | 0.058 | 0.111 | 0.076 | 1 / 9 |
| Multinomial Naive Bayes | 0.606 | 0.228 | 0.183 | 0.171 | 3 / 9 |
| Linear SVM | 0.485 | 0.259 | 0.259 | 0.253 | 7 / 9 |
| Ensemble (LR + SVM) | 0.453 | 0.250 | 0.280 | 0.256 | 8 / 9 |
| **Logistic Regression** ✓ | **0.485** | **0.264** | **0.280** | **0.266** | **8 / 9** |
 
> **Why macro F1, not accuracy?** The dataset is severely imbalanced. Naive Bayes achieves the highest accuracy (0.606) but only detects 3 of 9 classes — its accuracy comes almost entirely from over-predicting the dominant class. Macro F1 averages performance equally across all 9 classes, penalising models that ignore minority categories. It is the only metric that reflects the actual goal of this task.
 
**Final model: Logistic Regression** with TF-IDF (unigrams + bigrams), `C=1`, `class_weight='balanced'`.
 
---
 
## Important Notes
 
- **No data leakage:** TF-IDF is fitted on training data only and applied to validation. The official test set is never used during training, tuning, or model selection.
- **Reproducibility:** All splits and model training use `random_state=42`.
- **Evaluation metric:** All model selection is based on macro F1-score, not accuracy. See the *Why Macro F1 Is the Primary Metric* section in the notebook for full justification.
- **Test set:** The official test set does not contain ground-truth labels. It was used only for final competition-style prediction and plays no role in the evaluation reported here.
 