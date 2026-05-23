# Game-Design-and-Toxicity-Analysis-Scripts

This repository contains the analysis scripts used in the manuscript "Game Design and Toxicity: A Topic Modelling Study of Player Reports on Reddit".

It includes code for data preprocessing, data cleaning, hyperparameter tuning, and topic modelling. These materials are provided as supplementary resources to the manuscript.

Raw data are not included due to ethical restrictions. Custom stopwords and preprocessing decisions are fully documented in the manuscript. Threshold values and model parameters are explicitly defined within the code.

To support reproducibility, the analysis pipeline should be run in the following steps:

1. Data Preprocessing
   - Loading and initial preparation of the raw corpus
   - Basic formatting and text standardisation

2. Frequency-Based Filtering (Common/Uncommon Terms Removal)
   - Application of dictionary filtering using frequency thresholds (no_below, no_above)
   - Removal of extremely rare and overly frequent terms

3. Targeted Term Removal (Custom Stopwords)
   - Application of dataset-specific stopword list
   - Full stopword dictionary and rationale for inclusion/exclusion are documented in the manuscript

4. Text Normalisation (Stemming / Lemmatization)
   - Token normalisation applied as described in the manuscript
   - Full preprocessing decisions are detailed in the Methods section

5. Hyperparameter Tuning
   - Grid search over number of topics and LDA parameters (alpha, beta)
   - Model selection based on coherence score evaluation

6. Final Topic Modelling (LDA)
   - Training of final LDA model using selected optimal parameters
   - Extraction of topic distributions and model outputs
