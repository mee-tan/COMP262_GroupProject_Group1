# COMP262 - Phase 1 Group Project - Group 1
# Members: Misha Mansoor, Syed Hussain, Syeda Farwah Fatema
# Date: 05/10/2026

"""
Dataset data exploration: List the main finding of the dataset. Be thorough and creative.
For example, look at:
a. Counts, averages
b. Distribution of the number of reviews across products
c. Distribution of the number of reviews per product
d. Distribution of reviews per user
e. Review lengths and outliers
f. Analyze lengths
g. Check for duplicates

2. Text basic pre-processing:
a. Label your data based on the value of “rating of the product” i.e. as follows:
i. Ratings 4,5: Positive
ii. Rating 3: Neutral
iii. Ratings 1,2: Negative
b. Chose the appropriate columns for your sentiment analyzer. (Give this some
thought) and mention in your report why you chose each column.
c. Check for outliers

3. Study the below three Lexicons packages and choose two for model building justify why
you chose them:
i. Valence Aware Dictionary and Sentiment Reasoner (VADR) you can find
out more information here: https://github.com/cjhutto/vaderSentiment
ii. TextBlob you can find out more information here:
https://textblob.readthedocs.io/en/dev/quickstart.html
iii. SENTIWORDNET you can find more information here:
http://nmis.isti.cnr.it/sebastiani/Publications/LREC10.pdf
"""
# ============================
#  IMPORTS
# ============================
import json
from pathlib import Path
import pandas as pd

# ===========
#  DATASET LOADING
# ===========

BASE_DIR = Path(__file__).resolve().parent

data = []
with open(BASE_DIR / 'AMAZON_FASHION.json', "r") as file:
    for line in file:
        if line.strip():  # Skip empty lines
            data.append(json.loads(line)) # append each JSON object to the data list

print("Dataset loaded successfully.....")

# Load the jsonl data list into a pandas DataFrame for easier analysis
df = pd.DataFrame(data)

print("DataFrame created successfully......")

# =========================================================
#  DATA EXPLORATION
# =========================================================
# Dataset data exploration: List the main finding of the dataset. Be thorough and creative.
# For example, look at:
# a. Counts, averages
# b. Distribution of the number of reviews across products
# c. Distribution of the number of reviews per product
# d. Distribution of reviews per user
# e. Review lengths and outliers
# f. Analyze lengths
# g. Check for duplicates 
# ===================

# Counts and averages 
print ("="*50 ,"\n")
print("DATA EXPLORATION")
print ("="*50 ,"\n")

print("\nDataFrame shape:", df.shape)
print("\nDataFrame columns:", df.columns.tolist())
print("\nTotal number of reviews:", len(df))
print("\nDataFrame info:", df.info())

print ("\nAverage rating:", df['overall'].mean())

# Distribution of the number of reviews across products
reviews_across_products = df.groupby('asin').size()
print("\nDistribution of the number of reviews across products:", reviews_across_products.describe())

# Distribution of the number of reviews per product
product_review_distribution = reviews_across_products.value_counts().sort_index()
print("\nDistribution of the number of reviews per product:", product_review_distribution)

# Distribution of reviews per user
reviews_per_user = df.groupby('reviewerID').size()
print("\nDistribution of reviews per user:", reviews_per_user.describe())

# Review lengths and outliers
df['review_length'] = df['reviewText'].fillna('').astype(str).apply(len)
print("\nReview lengths:", df['review_length'].describe())

# Outliers using IQR Method
# Interquartile Range (IQR): The difference between the 75th percentile (Q3) and the 25th percentile (Q1).
Q1 = df['review_length'].quantile(0.25) # 25th percentile
Q3 = df['review_length'].quantile(0.75) # 75th percentile
IQR = Q3 - Q1 # Interquartile Range

upper_bound = Q3 + 1.5 * IQR
lower_bound = Q1 - 1.5 * IQR

outliers = df[(df['review_length'] < (lower_bound)) | (df['review_length'] > (upper_bound))]
print("\nNumber of outliers in review lengths:", len(outliers))

# Analyze lengths
print("\nAverage review length:", df['review_length'].mean())
print("\nMinimum review length:", df['review_length'].min())
print("\nMaximum review length:", df['review_length'].max())

# Check for duplicates
#duplicate_rows = df.duplicated()
#print("Total duplicate rows:", duplicate_rows.sum())

duplicates = df[
    df.duplicated(
        subset=['reviewerID', 'asin'],
        keep=False
    )
]

print("\nTop 10 duplicate rows:", duplicates.head(10))

# =========================================================
#  TEXT BASIC PRE-PROCESSING
# =========================================================
# a. Label your data based on the value of “rating of the product” i.e. as follows:
# i.  Ratings 4,5: Positive
# ii. Rating 3:    Neutral
# iii.Ratings 1,2: Negative

# b. Chose the appropriate columns for your sentiment analyzer. (Give this some
# thought) and mention in your report why you chose each column.

# c. Check for outliers
# ===================
print ("="*50 ,"\n")
print("TEXT BASIC PRE-PROCESSING")
print ("="*50 ,"\n")

# Step a : Labeling the data 
def assign_sentiment(rating):
    if rating in [4, 5]:
        return 'Positive'
    elif rating == 3:
        return 'Neutral'
    elif rating in [1, 2]:
        return 'Negative'

df['sentiment'] = df['overall'].apply(assign_sentiment)

print("\nTop 5 positive and negative ratings:","\n", 
      df[['overall', 'sentiment']].head()) 

print("\nSentiment counts:","\n", 
      df['sentiment'].value_counts())

# check the data 
print("\nTop 10 positive and negative ratings:","\n",df[['overall', 'sentiment']].head(10))

# Step b 
# Feature Selection 
# Input features
X = df[['reviewText', 'summary']]

y = df['sentiment'] # Target variable

# Shape
print("\nX shape:", X.shape)
print("\ny shape:", y.shape)

# Step C 
# Outliers
def check_outliers(df):
    Q1 = df['review_length'].quantile(0.25) # 25th percentile
    Q3 = df['review_length'].quantile(0.75) # 75th percentile

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = df[
        (df['review_length'] < lower_bound) |
        (df['review_length'] > upper_bound)
    ]

    return outliers

outliers = check_outliers(df)
print("\nLower bound:", lower_bound)
print("\nUpper bound:", upper_bound)

# =========================================================
# STEP 4: TEXT PREPROCESSING FOR VADER AND TEXTBLOB
# =========================================================

import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob

# Download the NLTK resources needed for tokens, stop words,
# POS tags and WordNet lemmatization (only downloads the first time)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)
nltk.download('averaged_perceptron_tagger_eng', quiet=True)

# Handle missing review text and summaries
df['reviewText'] = df['reviewText'].fillna('')
df['summary'] = df['summary'].fillna('')

# Combine review summary and full review text
df['text'] = df['summary'] + ' ' + df['reviewText']

# Remove extra whitespace
df['text'] = df['text'].apply(
    lambda x: re.sub(r'\s+', ' ', x).strip()
)

# VADER preprocessing: Preserve original capitalization and punctuation
df['vader_text'] = df['text']

# TextBlob preprocessing: Convert text to lowercase
df['textblob_text'] = df['text'].str.lower()

# Remove reviews with empty text
df = df[df['text'].str.strip() != ''].copy()

print("\nSTEP 4: TEXT PREPROCESSING")
print("Total reviews after preprocessing:", len(df))
print(df[['vader_text', 'textblob_text']].head())

# ---------------------------------------------------------
# Tokenization, stop words and lemmatization (for TextBlob)
# ---------------------------------------------------------

# Stop words: we keep negation words because they change the sentiment
# ("not good" is negative, "good" is positive)
negation_words = {'no', 'not', 'nor', 'never', "n't", 'very', 'too', 'but'}
stop_words = set(stopwords.words('english')) - negation_words

lemmatizer = WordNetLemmatizer()

# Convert the POS tag from nltk to the WordNet format
# so the lemmatizer knows if the word is a noun, verb, adjective or adverb
def get_wordnet_pos(tag):
    if tag.startswith('J'):
        return wordnet.ADJ
    elif tag.startswith('V'):
        return wordnet.VERB
    elif tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN

# Step 1: Tokenize the text into words
def get_tokens(text):
    return word_tokenize(text)

# Step 2: Remove punctuation, numbers and stop words
def remove_stopwords(tokens):
    return [word for word in tokens
            if (word.isalpha() or word == "n't") and word not in stop_words]

# Step 3: Lemmatize each word using its POS tag (WordNet)
def lemmatize_tokens(tokens):
    tagged = nltk.pos_tag(tokens)
    return [lemmatizer.lemmatize(word, get_wordnet_pos(tag)) for word, tag in tagged]


# =========================================================
# STEP 5: RANDOMLY SELECT 1000 REVIEWS
# =========================================================

# Randomly select 1000 reviews using a fixed random seed
sample_df = df.sample(n=1000, random_state=42).copy()

# Reset the index
sample_df.reset_index(drop=True, inplace=True)

print("\nSTEP 5: RANDOM SAMPLING")
print("Total sampled reviews:", len(sample_df))

print("\nSentiment distribution in sample:")
print(sample_df['sentiment'].value_counts())

# Apply tokenization, stop word removal and lemmatization to the sample
# (done on the 1000 reviews because POS tagging is slow on the full dataset)
sample_df['tokens'] = sample_df['textblob_text'].apply(get_tokens)
sample_df['tokens_no_stopwords'] = sample_df['tokens'].apply(remove_stopwords)
sample_df['lemmas'] = sample_df['tokens_no_stopwords'].apply(lemmatize_tokens)

# TextBlob gets the lemmatized text (lowercase, no stop words, base word forms)
sample_df['textblob_text'] = sample_df['lemmas'].apply(lambda x: ' '.join(x))

print("\nTokens, stop words and lemmatization example:")
print("Original text   :", sample_df['text'][0])
print("Tokens          :", sample_df['tokens'][0])
print("No stop words   :", sample_df['tokens_no_stopwords'][0])
print("Lemmas          :", sample_df['lemmas'][0])

print("\nAverage number of tokens before cleaning:",
      sample_df['tokens'].apply(len).mean())
print("Average number of tokens after cleaning:",
      sample_df['lemmas'].apply(len).mean())

# ---------------------------------------------------------
# TF-IDF
# ---------------------------------------------------------
# TF-IDF shows the most important words in each sentiment class
tfidf = TfidfVectorizer(max_features=5000)
tfidf_matrix = tfidf.fit_transform(sample_df['textblob_text'])
words = tfidf.get_feature_names_out()

print("\nTF-IDF matrix shape:", tfidf_matrix.shape)

for label in ['Positive', 'Neutral', 'Negative']:
    rows = (sample_df['sentiment'] == label).values
    if rows.sum() == 0:
        continue
    mean_scores = tfidf_matrix[rows].mean(axis=0).A1
    top_words = pd.Series(mean_scores, index=words).sort_values(ascending=False).head(10)
    print(f"\nTop 10 TF-IDF words - {label}:")
    print(top_words)

# Save the selected reviews
sample_df.to_csv("sampled_1000_reviews.csv", index=False)

print("\n1000 reviews saved successfully!")

# =========================================================
# STEP 6: SENTIMENT ANALYSIS USING TWO LEXICONS
# =========================================================

# Initialize VADER
vader_analyzer = SentimentIntensityAnalyzer()

# ---------------------------------------------------------
# MODEL 1: VADER
# ---------------------------------------------------------

# Calculate VADER compound sentiment scores
sample_df['VADER_Score'] = sample_df['vader_text'].apply(
    lambda x: vader_analyzer.polarity_scores(x)['compound']
)

# Classify VADER predictions
sample_df['VADER_Prediction'] = sample_df['VADER_Score'].apply(
    lambda score: 'Positive' if score >= 0.05
    else 'Negative' if score <= -0.05
    else 'Neutral'
)

# ---------------------------------------------------------
# MODEL 2: TEXTBLOB
# ---------------------------------------------------------

# Calculate TextBlob polarity scores
sample_df['TextBlob_Score'] = sample_df['textblob_text'].apply(
    lambda x: TextBlob(x).sentiment.polarity
)

# Classify TextBlob predictions
sample_df['TextBlob_Prediction'] = sample_df['TextBlob_Score'].apply(
    lambda score: 'Positive' if score > 0
    else 'Negative' if score < 0
    else 'Neutral'
)

# ---------------------------------------------------------
# DISPLAY RESULTS
# ---------------------------------------------------------

print("\nSTEP 6: SENTIMENT MODELLING")

print("\nVADER Prediction Distribution:")
print(sample_df['VADER_Prediction'].value_counts())

print("\nTextBlob Prediction Distribution:")
print(sample_df['TextBlob_Prediction'].value_counts())

print("\nSample Model Predictions:")
print(sample_df[[
    'sentiment',
    'VADER_Score',
    'VADER_Prediction',
    'TextBlob_Score',
    'TextBlob_Prediction'
]].head(10))

# Save predictions for Step 7 validation
sample_df.to_csv("sentiment_predictions.csv", index=False)

print("\nBoth models completed successfully!")
print("Results saved to sentiment_predictions.csv")

# =========================================================
# STEP 7: VALIDATE AND COMPARE BOTH MODELS
# =========================================================

from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_recall_fscore_support
)

labels = ['Negative', 'Neutral', 'Positive']
results = []

for model in ['VADER', 'TextBlob']:
    y_true = sample_df['sentiment']
    y_pred = sample_df[f'{model}_Prediction']

    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average='macro', zero_division=0
    )

    print(f"\n{model} Evaluation Results")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, labels=labels, zero_division=0))

    print("\nConfusion Matrix:")
    print(pd.DataFrame(
        confusion_matrix(y_true, y_pred, labels=labels),
        index=labels, columns=labels
    ))

    results.append({
        'Model': model,
        'Accuracy': round(accuracy, 4),
        'Precision': round(precision, 4),
        'Recall': round(recall, 4),
        'F1-Score': round(f1, 4)
    })

# Model comparison table
comparison = pd.DataFrame(results)

print("\nSTEP 7: MODEL COMPARISON")
print(comparison.to_string(index=False))

comparison.to_csv("step7_comparison.csv", index=False)

print("\nComparison saved to step7_comparison.csv")

# =========================================================
# Phase 2: Dec 5th 2026
# =========================================================

"""
Modeling (Sentiment Analysis) Machine Learning approach:
a. Select a subset of the original data minimum 2000 reviews, check point 14 below
as you select the subset.
b. Carry out data exploration on the subset and pre-processing and justify each
step of preprocessing.
c. Represent your text using one of the text represtations discussed in the course,
make sure to note in your report why you chose that representation.
d. Split the data into 70% for training and 30% for testing,—Use stratified splitting
based on the rating value field.
e. Build two sentiment analysis models using 70% of the data. Choose two of the
following Machine Learning algorithms to build and fine tune your models:
i. Logistic Regression
ii. SVM
iii. Naï ve Bayes
iv. Gradient Boosting
v. MLP
12. Note the results of the training process in your report.
"""
# ============================
#  IMPORTS
# ============================
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

print ("="*50 ,"\n")
print("PHASE 2: MACHINE LEARNING APPROACH")
print ("="*50 ,"\n")

# The full dataset is mostly Positive, so a random subset would be
# heavily imbalanced and the models would just learn to predict "Positive".
# We take 1000 reviews from each sentiment class (3000 reviews in total)
# so every class is represented equally.
# Reviews used in the Phase 1 sample are excluded so both phases use different data.

REVIEWS_PER_CLASS = 1000

dataset_keys = set(zip(sample_df['reviewerID'], sample_df['asin'], sample_df['unixReviewTime']))
remaining_df = df[[
    (r, a, t) not in dataset_keys
    for r, a, t in zip(df['reviewerID'], df['asin'], df['unixReviewTime'])
]]

subset_df = (
    remaining_df
    .groupby('sentiment', group_keys=False)
    .apply(lambda g: g.sample(n=min(REVIEWS_PER_CLASS, len(g)), random_state=42))
    .reset_index(drop=True)
)

print("\nSTEP A: SUBSET SELECTION")
print("Subset shape:", subset_df.shape)

# =========================================================
# PHASE 2 - DATA EXPLORATION ON THE SUBSET
# =========================================================
# b. Carry out data exploration on the subset and pre-processing and justify each
# step of preprocessing.
# ===================

print("\nSTEP B: DATA EXPLORATION ON THE SUBSET")

print("\nSentiment counts:\n", subset_df['sentiment'].value_counts())
print("\nRating counts:\n", subset_df['overall'].value_counts().sort_index())
print("\nAverage rating:", subset_df['overall'].mean())

print("\nNumber of unique products:", subset_df['asin'].nunique())
print("Number of unique users:", subset_df['reviewerID'].nunique())

print("\nReviews per product:", subset_df.groupby('asin').size().describe())
print("\nReviews per user:", subset_df.groupby('reviewerID').size().describe())

print("\nReview lengths:", subset_df['review_length'].describe())
print("\nAverage review length by sentiment:\n",
      subset_df.groupby('sentiment')['review_length'].mean())

subset_outliers = check_outliers(subset_df)
print("\nNumber of outliers in review lengths:", len(subset_outliers))

print("\nDuplicate review texts:", subset_df.duplicated(subset=['text']).sum())
print("Missing values in text:", (subset_df['text'].str.strip() == '').sum())

# =========================================================
# PHASE 2  PRE-PROCESSING
# =========================================================
# b. Carry out data exploration on the subset and pre-processing and justify each
# step of preprocessing.
# ===================
# 1. Remove duplicate reviews: the same text twice would give the model
#    the same example twice and could end up in both train and test.
# 2. Lowercase: "Great" and "great" should be the same feature.
# 3. Tokenization: split the text into words so each word can be a feature.
# 4. Remove punctuation, numbers and stop words: words like "the", "is",
#    "and" appear in every review and do not help to tell the classes
#    apart. Negation words ("not", "no", "never") are KEPT because
#    "not good" means the opposite of "good".
# 5. Lemmatization with WordNet (using POS tags): "loved", "loves",
#    "loving" all become "love", which reduces the number of features
#    and groups words with the same meaning.

subset_df = subset_df.drop_duplicates(subset=['text']).reset_index(drop=True)
print("\nShape after removing duplicates:", subset_df.shape)

subset_df['tokens'] = subset_df['text'].str.lower().apply(get_tokens)
subset_df['tokens_no_stopwords'] = subset_df['tokens'].apply(remove_stopwords)
subset_df['lemmas'] = subset_df['tokens_no_stopwords'].apply(lemmatize_tokens)
subset_df['clean_text'] = subset_df['lemmas'].apply(lambda x: ' '.join(x))

# Remove reviews that are empty after cleaning
subset_df = subset_df[subset_df['clean_text'].str.strip() != ''].reset_index(drop=True)

print("\nPre-processing example:")
print("Original text :", subset_df['text'][0])
print("Tokens        :", subset_df['tokens'][0])
print("No stop words :", subset_df['tokens_no_stopwords'][0])
print("Lemmas        :", subset_df['lemmas'][0])

print("\nAverage number of tokens before cleaning:",
      subset_df['tokens'].apply(len).mean())
print("Average number of tokens after cleaning:",
      subset_df['lemmas'].apply(len).mean())
print("Final subset size:", len(subset_df))

# =========================================================
# PHASE 2 - TEXT REPRESENTATION (TF-IDF)
# =========================================================
# c. Represent your text using one of the text represtations discussed in the course,
# make sure to note in your report why you chose that representation.
# ===================
# We use TF-IDF (Term Frequency - Inverse Document Frequency):
# - Bag of Words only counts words, so common words like "product"
#   get high values even though they appear in every class.
# - TF-IDF gives a higher weight to words that are frequent in a review
#   but rare in the other reviews, so words like "return", "cheap",
#   "perfect" stand out.
# - We also use bigrams (2 words) so phrases like "not good" and
#   "too small" are kept as one feature.
# The TfidfVectorizer is placed inside a Pipeline so it is fitted ONLY on
# the training data (no information from the test data leaks into training).

X = subset_df['clean_text']
y = subset_df['sentiment']

tfidf_preview = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
tfidf_preview_matrix = tfidf_preview.fit_transform(X)
print("\nSTEP C: TEXT REPRESENTATION")
print("TF-IDF matrix shape (unigrams + bigrams):", tfidf_preview_matrix.shape)

# =========================================================
# PHASE 2 70% TRAIN / 30% TEST (STRATIFIED ON RATING)
# =========================================================
# d. Split the data into 70% for training and 30% for testing,—Use stratified splitting
# based on the rating value field.
# ===================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=subset_df['overall']  # stratified on the rating value
)

print("\nSTEP D: TRAIN / TEST SPLIT")
print("Training set size:", len(X_train))
print("Testing set size:", len(X_test))
print("\nTraining ratings:\n", subset_df.loc[X_train.index, 'overall'].value_counts().sort_index())
print("\nTesting ratings:\n", subset_df.loc[X_test.index, 'overall'].value_counts().sort_index())

# =========================================================
# PHASE 2 BUILD AND FINE TUNE TWO MODELS
# =========================================================
# e. Build two sentiment analysis models using 70% of the data. Choose two of the
# following Machine Learning algorithms to build and fine tune your models:
# i.   Logistic Regression
# ii.  SVM
# iii. Naïve Bayes
# iv.  Gradient Boosting
# v.   MLP
# ===================
# We chose Logistic Regression and SVM:
# - Both work very well with high-dimensional, sparse data like TF-IDF.
# - Logistic Regression is simple, fast and gives class probabilities.
# - SVM (linear) finds the line with the largest margin between the
#   classes, which usually gives very good results on text classification.
# Fine tuning: GridSearchCV with 5-fold stratified cross validation on the
# training data, using macro F1 so all three classes count equally.

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    'Logistic Regression': (
        Pipeline([
            ('tfidf', TfidfVectorizer()),
            ('model', LogisticRegression(max_iter=1000, random_state=42))
        ]),
        {
            'tfidf__ngram_range': [(1, 1), (1, 2)],
            'tfidf__min_df': [1, 2],
            'model__C': [0.1, 1, 10],
            'model__class_weight': [None, 'balanced']
        }
    ),
    'SVM': (
        Pipeline([
            ('tfidf', TfidfVectorizer()),
            ('model', LinearSVC(random_state=42))
        ]),
        {
            'tfidf__ngram_range': [(1, 1), (1, 2)],
            'tfidf__min_df': [1, 2],
            'model__C': [0.01, 0.1, 1, 10],
            'model__class_weight': [None, 'balanced']
        }
    )
}

labels = ['Negative', 'Neutral', 'Positive']
ml_results = []
best_models = {}

for name, (pipeline, param_grid) in models.items():
    print ("\n" + "="*50)
    print(f"TRAINING: {name}")
    print ("="*50)

    grid = GridSearchCV(
        pipeline, param_grid,
        cv=cv, scoring='f1_macro', n_jobs=-1
    )
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_
    best_models[name] = best_model

    # Training results
    train_pred = best_model.predict(X_train)
    train_accuracy = accuracy_score(y_train, train_pred)

    print("\nBest parameters:", grid.best_params_)
    print("Best cross-validation F1 (macro):", round(grid.best_score_, 4))
    print("Training accuracy:", round(train_accuracy, 4))
    print("Number of TF-IDF features:", len(best_model.named_steps['tfidf'].get_feature_names_out()))

    # Part 13 – Testing results
    test_pred = best_model.predict(X_test)
    test_accuracy = accuracy_score(y_test, test_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, test_pred, labels=labels, average='macro', zero_division=0
    )

    print("\nTest accuracy:", round(test_accuracy, 4))
    print("\nClassification Report (test set):")
    print(classification_report(y_test, test_pred, labels=labels, zero_division=0))

    print("\nConfusion Matrix (test set):")
    print(pd.DataFrame(
        confusion_matrix(y_test, test_pred, labels=labels),
        index=labels, columns=labels
    ))

    # Most important words for each class
    feature_names = best_model.named_steps['tfidf'].get_feature_names_out()
    coefficients = best_model.named_steps['model'].coef_
    classes = best_model.named_steps['model'].classes_
    for i, label in enumerate(classes):
        top_features = pd.Series(coefficients[i], index=feature_names).sort_values(ascending=False).head(10)
        print(f"\nTop 10 words for {label}:", list(top_features.index))

    ml_results.append({
        'Model': name,
        'Best Parameters': grid.best_params_,
        'CV F1 (macro)': round(grid.best_score_, 4),
        'Train Accuracy': round(train_accuracy, 4),
        'Test Accuracy': round(test_accuracy, 4),
        'Precision': round(precision, 4),
        'Recall': round(recall, 4),
        'F1-Score': round(f1, 4)
    })
    
# =========================================================
# PHASE 2: MODEL COMPARISON
# =========================================================

ml_comparison = pd.DataFrame(ml_results)

print("\nPHASE 2: MODEL COMPARISON")
print(ml_comparison.drop(columns=['Best Parameters']).to_string(index=False))

ml_comparison.to_csv("phase2_comparison.csv", index=False)

# Part 14 – Compare with the Phase 1 lexicon models on the SAME test set
test_texts = subset_df.loc[X_test.index]

vader_test_pred = test_texts['vader_text'].apply(
    lambda x: vader_analyzer.polarity_scores(x)['compound']
).apply(
    lambda score: 'Positive' if score >= 0.05
    else 'Negative' if score <= -0.05
    else 'Neutral'
)

textblob_test_pred = test_texts['clean_text'].apply(
    lambda x: TextBlob(x).sentiment.polarity
).apply(
    lambda score: 'Positive' if score > 0
    else 'Negative' if score < 0
    else 'Neutral'
)

all_results = []
for name, pred in [('VADER (Phase 1)', vader_test_pred),
                   ('TextBlob (Phase 1)', textblob_test_pred),
                   ('Logistic Regression', best_models['Logistic Regression'].predict(X_test)),
                   ('SVM', best_models['SVM'].predict(X_test))]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, pred, labels=labels, average='macro', zero_division=0
    )
    all_results.append({
        'Model': name,
        'Accuracy': round(accuracy_score(y_test, pred), 4),
        'Precision': round(precision, 4),
        'Recall': round(recall, 4),
        'F1-Score': round(f1, 4)
    })

final_comparison = pd.DataFrame(all_results)

print("\nLEXICON vs MACHINE LEARNING (same test set)")
print(final_comparison.to_string(index=False))

final_comparison.to_csv("lexicon_vs_ml_comparison.csv", index=False)

print("\nComparisons saved to phase2_comparison.csv and lexicon_vs_ml_comparison.csv")
