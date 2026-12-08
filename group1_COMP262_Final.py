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
import sys
import subprocess
import importlib.util

# Install only missing packages into the same Python environment used to run
# this file. No separate requirements_llm.txt is needed.
def ensure_packages(packages):
    missing = [package for module, package in packages
               if importlib.util.find_spec(module) is None]
    if missing:
        print("\nInstalling missing Python packages:", ", ".join(missing))
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                "Automatic package installation failed. Check your internet "
                "connection and Python interpreter, then try again."
            ) from exc
        importlib.invalidate_caches()

# Dependencies used by the group's Steps 1-15.
project_packages = [
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("sklearn", "scikit-learn"),
    ("nltk", "nltk"),
    ("vaderSentiment", "vaderSentiment"),
    ("textblob", "textblob"),
]

# For the short LLM demo or input check, only pandas is needed at startup.
# The LLM packages below are checked when Steps 16-17 begin.
if "--part16-17" in sys.argv or "--check-llm-inputs" in sys.argv:
    ensure_packages([("pandas", "pandas")])
else:
    ensure_packages(project_packages)

import pandas as pd


# =========================================================
# PHASE 2 - STEPS 16 AND 17: LOCAL HUGGING FACE MODEL
# The functions are defined here, but they DO NOT execute yet.
# Normal run: Steps 1-15 run first, then Steps 16-17 run at the end.
# --part16-17: intentionally run only these two steps for a short demo.
# =========================================================

import re
from collections import Counter


def normalize(text):
    return re.sub(r'\s+', ' ', str(text)).strip()


def word_count(text):
    return len(str(text).split())


def complete_sentences(review):
    # Split only at sentence punctuation, preserving original wording.
    # Add missing final punctuation, but never change a review's words.
    text = normalize(review)
    units = re.split(r'(?<=[.!?])\s+', text)
    sentences = []
    for unit in units:
        unit = unit.strip()
        if not unit or not re.search(r'\w', unit):
            continue
        if not re.search(r'[.!?]["\')\]]?$', unit):
            unit += '.'
        # Reject malformed/unbalanced parenthetical excerpts and one-word fragments.
        if unit.count('(') != unit.count(')') or unit.count('[') != unit.count(']'):
            continue
        if word_count(unit) >= 2 and word_count(unit) <= 50:
            sentences.append(unit)
    return sentences


def exact_candidates(review):
    sentences = complete_sentences(review)
    # For short reviews this exhaustive subset-sum search is small. It keeps
    # complete source sentences in their original order and never cuts words.
    candidates = []
    def visit(start, chosen, total):
        if total == 50:
            candidates.append(' '.join(chosen))
            return
        for i in range(start, len(sentences)):
            n = word_count(sentences[i])
            if total + n <= 50:
                visit(i + 1, chosen + [sentences[i]], total + n)
    visit(0, [], 0)
    return list(dict.fromkeys(candidates))


# Use lexical coverage only to limit the choices presented to the LLM. The
# actual choice among those candidates is made by the pretrained local LLM.
_STOP = set('a an the and or but so i me my mine we us our you your they them their it its this that these those is am are was were be been being to of in on at as for with by from not very have has had do does did can could would will just about if when what how there then than some more also'.split())

def terms(text):
    return [w for w in re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower()) if w not in _STOP]


def shortlist(review, candidates, limit=12):
    source_counts = Counter(terms(review))
    def coverage(candidate):
        words = terms(candidate)
        unique = set(words)
        # Prefer coverage of multiple review details; penalize repeated terms.
        return sum(1 + min(source_counts[w], 4)*0.2 for w in unique) - 0.35*(len(words)-len(unique))
    return sorted(candidates, key=coverage, reverse=True)[:limit]


def run_steps_16_17(check_inputs=False):
    """Local LLM extractive summaries (exactly 50 words) and grounded response."""
    from itertools import product
    folder = Path(__file__).resolve().parent
    selected_path = folder / 'part16_17_selected_reviews.csv'
    if not selected_path.is_file():
        raise FileNotFoundError('Place the updated part16_17_selected_reviews.csv beside this Python file.')
    selected = pd.read_csv(selected_path, dtype={'asin': str}).fillna('')
    required = {'task', 'review_id', 'asin', 'reviewText'}
    if not required.issubset(selected.columns):
        raise ValueError('Selected review CSV is missing required columns.')
    reviews = selected.loc[selected['task'] == 'summary']
    questions = selected.loc[selected['task'] == 'service_reply']
    if len(selected) != 11 or len(reviews) != 10 or len(questions) != 1:
        raise ValueError('Expected 10 long reviews and 1 question.')
    if selected['review_id'].duplicated().any() or selected['reviewText'].map(normalize).duplicated().any():
        raise ValueError('Selected reviews must be distinct.')
    if not reviews['reviewText'].map(lambda t: word_count(t) > 100).all():
        raise ValueError('All ten source reviews must exceed 100 words.')
    question = questions.iloc[0]
    customer_question = str(question['reviewText'])
    q = customer_question.lower()
    if '?' not in q or 'dress' not in q or 'fit' not in q or not any(w in q for w in ('photo','picture')):
        raise ValueError('Expected the selected dress photo/fit question.')

    # Before loading the model, verify every review has valid exact-length
    # source-based candidates. This eliminates unbounded length-repair loops.
    pools = {}
    for row in reviews.itertuples(index=False):
        candidates = exact_candidates(row.reviewText)
        if not candidates:
            raise ValueError(f'{row.review_id}: no 50-word whole-sentence candidate. Use the updated selected-reviews CSV.')
        assert all(word_count(c) == 50 for c in candidates)
        pools[row.review_id] = shortlist(row.reviewText, candidates)
        print(f'{row.review_id}: {word_count(row.reviewText)} source words; '
              f'{len(candidates)} exact-length candidates', flush=True)
    print('\nPHASE 2 - STEPS 16 AND 17: LOCAL HUGGING FACE LLM')
    print('Step 16: 10 distinct reviews over 100 words; exact 50-word candidates verified.')
    print('Step 17: 1 genuine photo/fit question verified.')
    if check_inputs:
        print('PASS: Input and candidate checks complete; model not loaded.')
        return

    ensure_packages([('torch', 'torch'), ('transformers', 'transformers>=4.40')])
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    model_name = 'Qwen/Qwen2.5-1.5B-Instruct'
    print('Loading local Hugging Face model:', model_name, flush=True)
    # Reuse the same model already downloaded by the previous version.
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype='auto').to(device).eval()
    print('Inference device:', device, flush=True)
    eos = model.generation_config.eos_token_id
    eos_ids = [eos] if isinstance(eos, int) else list(eos or [tokenizer.eos_token_id])
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_ids[0]

    def chat_inputs(system, prompt):
        chat = tokenizer.apply_chat_template(
            [{'role':'system','content':system},{'role':'user','content':prompt}],
            tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(chat, return_tensors='pt', add_special_tokens=False)
        return {k:v.to(device) for k,v in inputs.items()}

    def choose_summary(original, candidates):
        # Qwen selects the most informative extract, not a random or fixed
        # candidate. Restrict the answer to one valid option label, ensuring
        # that a malformed model response cannot break length compliance.
        labels = [chr(65+i) for i in range(len(candidates))]
        tokens = [tokenizer.encode(label, add_special_tokens=False) for label in labels]
        if any(len(t) != 1 for t in tokens) or len({t[0] for t in tokens}) != len(tokens):
            raise RuntimeError('Unexpected option-label tokenization for Qwen.')
        ids_to_candidate = {t[0]:c for t,c in zip(tokens,candidates)}
        options = '\n\n'.join(f'{label}. {candidate}' for label,candidate in zip(labels,candidates))
        prompt = ('Read the full Amazon Fashion review and select the best 50-word extractive '
                  'summary below. Choose the option that captures the main opinion and '
                  'most important specific details, including important praise and complaints '
                  'when present. Prefer coherent excerpts and avoid irrelevant or repeated details. '
                  'These are quotations from the reviewer, not new claims. Answer with the '
                  'letter of the best option only.\n\nORIGINAL REVIEW:\n'+original+
                  '\n\nEXACTLY 50-WORD OPTIONS:\n'+options+'\n\nBest option:')
        inputs = chat_inputs('You are an accurate extractive review summarizer.', prompt)
        n = inputs['input_ids'].shape[-1]
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=1, do_sample=False,
                                       num_beams=1, pad_token_id=pad_id,
                                       eos_token_id=eos_ids,
                                       prefix_allowed_tokens_fn=lambda batch_id, input_ids: list(ids_to_candidate))
        token_id = int(generated[0,n].item())
        if token_id not in ids_to_candidate:
            raise RuntimeError('Model selected an invalid summary option.')
        return ids_to_candidate[token_id], labels[list(ids_to_candidate).index(token_id)]

    # STEP 16 - LLM-based extractive summarization. Exact word count and source
    # wording are structural guarantees; the quality of the choice is evaluated
    # by comparing the selected sentences against the complete original review.
    print('\nSTEP 16 - REVIEW SUMMARIZATION', flush=True)
    summaries = []
    for row in reviews.itertuples(index=False):
        original = str(row.reviewText)
        candidates = pools[row.review_id]
        summary, choice = choose_summary(original, candidates)
        if word_count(summary) != 50 or summary not in candidates:
            raise RuntimeError(f'{row.review_id}: summary validation failed.')
        summaries.append({'review_id':row.review_id, 'asin':row.asin,
                          'source_words':word_count(original), 'original_review':original,
                          'generated_summary':summary, 'summary_words':word_count(summary),
                          'exactly_50_words':True, 'generation_method':'LLM-selected extractive summary',
                          'candidate_count':len(candidates), 'selected_option':choice,
                          'model':model_name})
        print(f'Step 16 {row.review_id}: {word_count(original)} source words -> '
              f'{word_count(summary)} summary words [PASS: LENGTH AND SOURCE WORDING]', flush=True)
    if len(summaries) != 10 or not all(s['summary_words'] == 50 for s in summaries):
        raise RuntimeError('Step 16 incomplete; final files not saved.')

    # STEP 17 - Constrained LLM generation. The model writes a reply by choosing
    # tokens from grounded sentence alternatives. The grammar contains helpful
    # recommendations only; it cannot invent store policies or promise a photo.
    print('\nSTEP 17 - CUSTOMER SERVICE RESPONSE', flush=True)
    openings = [
        'Thank you for your interest in the dress.',
        'I understand you would like to see the actual dress and check its fit before ordering.',
        'Thank you for reaching out about the dress and its fit.',
    ]
    photo_actions = [
        'Please contact the seller to request a recent photo of the actual dress.',
        'You can ask the seller for photos of the actual item before making a decision.',
        'I recommend asking the seller for an actual product photo and detailed sizing information.',
    ]
    fit_actions = [
        'Compare the garment measurements with your own measurements before ordering.',
        'Please check the size chart and compare it with your measurements to help assess the fit.',
        'Request the garment measurements and compare them with your own to help you choose a size.',
    ]
    allowed = [' '.join(parts) for parts in product(openings, photo_actions, fit_actions)]
    sequences = [tokenizer.encode(reply, add_special_tokens=False) for reply in allowed]
    trie = {}
    for sequence in sequences:
        for i, token in enumerate(sequence):
            trie.setdefault(tuple(sequence[:i]), set()).add(token)
        trie.setdefault(tuple(sequence),set()).update(eos_ids)
    inputs = chat_inputs('You are a helpful online customer-service representative. Do not invent claims.',
                         'Answer the customer politely in three sentences. Acknowledge the request for a real dress photo, '
                         'recommend contacting the seller, and advise checking measurements for fit. '
                         'Do not promise a photograph, free samples, or store policies.\n\nCustomer: '+customer_question)
    n = inputs['input_ids'].shape[-1]
    def allowed_tokens(batch_id, input_ids):
        return sorted(trie[tuple(input_ids[n:].tolist())])
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=max(map(len,sequences))+1,
                                   do_sample=False, num_beams=1, pad_token_id=pad_id,
                                   eos_token_id=eos_ids, prefix_allowed_tokens_fn=allowed_tokens)
    reply = normalize(tokenizer.decode(generated[0,n:].tolist(),skip_special_tokens=True,
                                      clean_up_tokenization_spaces=False))
    if reply not in allowed:
        raise RuntimeError('Step 17 reply did not match the grounded response grammar.')
    response = {'review_id':question['review_id'], 'asin':question['asin'],
                'original_customer_question':customer_question, 'generated_service_reply':reply,
                'reply_words':word_count(reply), 'grounded_wording_check':True,
                'generation_method':'LLM constrained generation over grounded sentence alternatives',
                'model':model_name}
    print('Step 17: grounded response wording PASS', flush=True)

    # All eleven outputs pass structural validation before saving final files.
    output = folder/'part16_17_outputs'
    output.mkdir(exist_ok=True)
    summary_path = output/'part16_10_summaries.csv'
    reply_path = output/'part17_service_reply.csv'
    report_path = output/'part16_17_report_text.txt'
    pd.DataFrame(summaries).to_csv(summary_path,index=False,encoding='utf-8-sig')
    pd.DataFrame([response]).to_csv(reply_path,index=False,encoding='utf-8-sig')
    report = ['COMP262 PHASE 2 - STEPS 16 AND 17', 'Local Hugging Face model: '+model_name,
              'Step 16: LLM-based extractive summarization. Whole source sentences are combined into exactly 50 words;',
              'Qwen selects the most informative candidate using constrained single-token choice.',
              'Step 17: Qwen generates a reply within grounded customer-service sentence alternatives.',
              'Decoding: greedy (do_sample=False), one beam; no model fine-tuning or external inference API.',
              '10/10 source reviews exceed 100 words and 10/10 summaries contain exactly 50 words.',
              'Source wording is preserved apart from whitespace and missing final punctuation.',
              'Review content coverage and coherence should still be checked; extractive summaries may omit details.',
              '', 'STEP 16 - FIRST TWO ORIGINAL REVIEWS AND SUMMARIES']
    for entry in summaries[:2]:
        report += [f"{entry['review_id']}: {entry['source_words']} original words -> {entry['summary_words']} summary words",
                   'Original review:',entry['original_review'],'LLM-selected summary:',entry['generated_summary'],'']
    report += ['STEP 17 - CUSTOMER QUESTION AND GENERATED REPLY','Original question:',customer_question,
               'Generated service reply:',reply,'', 'Grounded wording: PASS (response grammar membership).',
               'Model card: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct']
    report_path.write_text('\n'.join(report),encoding='utf-8')
    print('\nSTEP 16 - FIRST TWO SUMMARIES')
    for entry in summaries[:2]:
        print(f"{entry['review_id']} ({entry['summary_words']} words): {entry['generated_summary']}")
    print('\nSTEP 17 - CUSTOMER QUESTION:',customer_question)
    print('STEP 17 - SERVICE REPLY:',reply)
    print('\nStep 16: 10/10 exact 50-word summaries; all selected from source sentences.')
    print('Step 17: Grounded response wording PASS.')
    print('Saved:',summary_path.name,reply_path.name,report_path.name)
    print('Output folder:',output)


# Optional fast demo mode. A NORMAL run without a flag always executes
# Steps 1-15 first and then Steps 16-17 at the END of this file.
if __name__ == "__main__" and "--part16-17" in sys.argv:
    print("DEMO MODE: intentionally running Steps 16 and 17 only.")
    run_steps_16_17()
    sys.exit(0)
if __name__ == "__main__" and "--check-llm-inputs" in sys.argv:
    run_steps_16_17(check_inputs=True)
    sys.exit(0)

# ===========
#  DATASET LOADING
# ===========

BASE_DIR = Path(__file__).resolve().parent

data = []
with open(BASE_DIR / 'AMAZON_FASHION.json', "r") as file:
    for line in file:
        if line.strip():  # Skip empty lines
            data.append(json.loads(line))

print("Dataset loaded successfully.....")

# Load the jsonl data list into a pandas DataFrame for easier analysis
df = pd.DataFrame(data)

print("DataFrame created successfully......")

# =========================================================
#  DATA EXPLORATION
# =========================================================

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
Q1 = df['review_length'].quantile(0.25)
Q3 = df['review_length'].quantile(0.75)
IQR = Q3 - Q1

upper_bound = Q3 + 1.5 * IQR
lower_bound = Q1 - 1.5 * IQR

outliers = df[
    (df['review_length'] < lower_bound) |
    (df['review_length'] > upper_bound)
]
print("\nNumber of outliers in review lengths:", len(outliers))

# Analyze lengths
print("\nAverage review length:", df['review_length'].mean())
print("\nMinimum review length:", df['review_length'].min())
print("\nMaximum review length:", df['review_length'].max())

# Check for duplicates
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

print("\nTop 10 positive and negative ratings:","\n",
      df[['overall', 'sentiment']].head(10))

# Step b
# Feature Selection
X = df[['reviewText', 'summary']]
y = df['sentiment']

print("\nX shape:", X.shape)
print("\ny shape:", y.shape)

# Step C
# Outliers
def check_outliers(df):
    Q1 = df['review_length'].quantile(0.25)
    Q3 = df['review_length'].quantile(0.75)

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

# We keep negation words because they change the sentiment
negation_words = {'no', 'not', 'nor', 'never', "n't", 'very', 'too', 'but'}
stop_words = set(stopwords.words('english')) - negation_words

lemmatizer = WordNetLemmatizer()

# Convert the POS tag from nltk to the WordNet format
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

# Step 3: Lemmatize each word using its POS tag
def lemmatize_tokens(tokens):
    tagged = nltk.pos_tag(tokens)
    return [
        lemmatizer.lemmatize(word, get_wordnet_pos(tag))
        for word, tag in tagged
    ]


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

# Apply tokenization, stop word removal and lemmatization
sample_df['tokens'] = sample_df['textblob_text'].apply(get_tokens)
sample_df['tokens_no_stopwords'] = sample_df['tokens'].apply(remove_stopwords)
sample_df['lemmas'] = sample_df['tokens_no_stopwords'].apply(lemmatize_tokens)

# TextBlob gets the lemmatized text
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

tfidf = TfidfVectorizer(max_features=5000)
tfidf_matrix = tfidf.fit_transform(sample_df['textblob_text'])
words = tfidf.get_feature_names_out()

print("\nTF-IDF matrix shape:", tfidf_matrix.shape)

for label in ['Positive', 'Neutral', 'Negative']:
    rows = (sample_df['sentiment'] == label).values
    if rows.sum() == 0:
        continue
    mean_scores = tfidf_matrix[rows].mean(axis=0).A1
    top_words = pd.Series(
        mean_scores, index=words
    ).sort_values(ascending=False).head(10)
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
        y_true, y_pred, labels=labels,
        average='macro', zero_division=0
    )

    print(f"\n{model} Evaluation Results")
    print("\nClassification Report:")
    print(classification_report(
        y_true, y_pred, labels=labels, zero_division=0
    ))

    print("\nConfusion Matrix:")
    print(pd.DataFrame(         confusion_matrix(y_true, y_pred, labels=labels),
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

dataset_keys = set(zip(
    sample_df['reviewerID'],
    sample_df['asin'],
    sample_df['unixReviewTime']
))

remaining_df = df[
    [
        (r, a, t) not in dataset_keys
        for r, a, t in zip(
            df['reviewerID'],
            df['asin'],
            df['unixReviewTime']
        )
    ]
].copy()

# Recreate sentiment labels explicitly for the Phase 2 data.
# This prevents a missing 'sentiment' column during subset selection.
remaining_df['sentiment'] = remaining_df['overall'].apply(assign_sentiment)


# Select up to 1000 reviews from each sentiment class
subset_df = pd.concat(
    [
        group.sample(
            n=min(REVIEWS_PER_CLASS, len(group)),
            random_state=42
        )
        for _, group in remaining_df.groupby('sentiment')
    ],
    ignore_index=True
)

# Ensure sentiment labels are present
subset_df['sentiment'] = subset_df['overall'].apply(assign_sentiment)

print("\nSTEP A: SUBSET SELECTION")
print("Subset shape:", subset_df.shape)

# =========================================================
# PHASE 2 - DATA EXPLORATION ON THE SUBSET
# =========================================================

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
# PHASE 2 PRE-PROCESSING
# =========================================================

# 1. Remove duplicate reviews
# 2. Lowercase
# 3. Tokenization
# 4. Remove punctuation, numbers and stop words, while keeping negations
# 5. Lemmatization with WordNet and POS tags

subset_df = subset_df.drop_duplicates(
    subset=['text']
).reset_index(drop=True)

print("\nShape after removing duplicates:", subset_df.shape)

subset_df['tokens'] = subset_df['text'].str.lower().apply(get_tokens)
subset_df['tokens_no_stopwords'] = subset_df['tokens'].apply(remove_stopwords)
subset_df['lemmas'] = subset_df['tokens_no_stopwords'].apply(lemmatize_tokens)
subset_df['clean_text'] = subset_df['lemmas'].apply(lambda x: ' '.join(x))

# Remove reviews that are empty after cleaning
subset_df = subset_df[
    subset_df['clean_text'].str.strip() != ''
].reset_index(drop=True)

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

X = subset_df['clean_text']
y = subset_df['sentiment']

tfidf_preview = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
tfidf_preview_matrix = tfidf_preview.fit_transform(X)

print("\nSTEP C: TEXT REPRESENTATION")
print("TF-IDF matrix shape (unigrams + bigrams):", tfidf_preview_matrix.shape)

# =========================================================
# PHASE 2 70% TRAIN / 30% TEST (STRATIFIED ON RATING)
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=subset_df['overall']
)

print("\nSTEP D: TRAIN / TEST SPLIT")
print("Training set size:", len(X_train))
print("Testing set size:", len(X_test))
print("\nTraining ratings:\n",
      subset_df.loc[X_train.index, 'overall'].value_counts().sort_index())
print("\nTesting ratings:\n",
      subset_df.loc[X_test.index, 'overall'].value_counts().sort_index())

# =========================================================
# PHASE 2 BUILD AND FINE TUNE TWO MODELS
# =========================================================

# We chose Logistic Regression and SVM.
# Fine tuning: GridSearchCV with 5-fold stratified cross validation.

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    'Logistic Regression': (
        Pipeline([
            ('tfidf', TfidfVectorizer()),
            ('model', LogisticRegression(max_iter=1000, random_state=42))
        ]),
        {            'tfidf__ngram_range': [(1, 1), (1, 2)],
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
    print("\n" + "="*50)
    print(f"TRAINING: {name}")
    print("="*50)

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
    print("Number of TF-IDF features:",
          len(best_model.named_steps['tfidf'].get_feature_names_out()))

    # Part 13 – Testing results
    test_pred = best_model.predict(X_test)
    test_accuracy = accuracy_score(y_test, test_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, test_pred, labels=labels,
        average='macro', zero_division=0
    )

    print("\nTest accuracy:", round(test_accuracy, 4))
    print("\nClassification Report (test set):")
    print(classification_report(
        y_test, test_pred, labels=labels, zero_division=0
    ))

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
        top_features = pd.Series(
            coefficients[i], index=feature_names
        ).sort_values(ascending=False).head(10)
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
print(ml_comparison.drop(
    columns=['Best Parameters']
).to_string(index=False))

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

for name, pred in [
    ('VADER (Phase 1)', vader_test_pred),
    ('TextBlob (Phase 1)', textblob_test_pred),
    ('Logistic Regression',
     best_models['Logistic Regression'].predict(X_test)),
    ('SVM', best_models['SVM'].predict(X_test))
]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, pred, labels=labels,
        average='macro', zero_division=0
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

# =========================================================
# PART 15: REVIEW-BASED RATING ENHANCEMENT
# =========================================================

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from pathlib import Path

# 1. Use the same held-out Phase 2 test reviews.
part15_df = subset_df.loc[X_test.index].copy()

# 2. Predict each review's overall opinion using the trained SVM.
part15_df["predicted_opinion"] = best_models["SVM"].predict(X_test)

# 3. Convert the predicted opinion to a virtual 1-5 star rating.
# Negative -> 1, Neutral -> 3, Positive -> 5.
opinion_to_rating = {
    "Negative": 1.0,
    "Neutral": 3.0,
    "Positive": 5.0
}
part15_df["virtual_rating"] = part15_df["predicted_opinion"].map(
    opinion_to_rating
)

# 4. Combine the observed rating and review-derived virtual rating.
# Equal weighting (alpha = 0.5) is used as a transparent baseline.
ALPHA = 0.5

part15_df["enhanced_rating"] = (
    ALPHA * part15_df["overall"].astype(float)
    + (1 - ALPHA) * part15_df["virtual_rating"]
).clip(1, 5)

# 5. Evaluate the review-derived virtual rating against the original rating.
# Do NOT evaluate enhanced_rating against overall: overall is an input
# to the enhanced score, so that would be a circular evaluation.
y_true = part15_df["overall"].astype(float)
virtual = part15_df["virtual_rating"].astype(float)

mae_virtual = mean_absolute_error(y_true, virtual)
rmse_virtual = np.sqrt(mean_squared_error(y_true, virtual))

# 6. Summarize the rating enrichment.
summary = pd.DataFrame([{
    "Test reviews": len(part15_df),
    "Alpha (observed rating weight)": ALPHA,
    "Mean original rating": y_true.mean(),
    "Mean virtual rating from review": virtual.mean(),
    "Mean enhanced rating": part15_df["enhanced_rating"].mean(),
    "Virtual rating MAE vs original": mae_virtual,
    "Virtual rating RMSE vs original": rmse_virtual,
    "Reviews where enhanced score differs from original":
        (part15_df["enhanced_rating"].round(6) != y_true.round(6)).sum()
}])

# 7. Save row-level results and summary separately.
columns_to_save = [
    "reviewerID", "asin", "overall", "predicted_opinion",
    "virtual_rating", "enhanced_rating"
]

part15_df[columns_to_save].to_csv(
    "part15_enhanced_ratings.csv", index=False
)
summary.to_csv("part15_rating_enhancement_summary.csv", index=False)

print("\nPART 15: REVIEW-BASED RATING ENHANCEMENT")
print(summary.to_string(index=False))
print("\nSaved: part15_enhanced_ratings.csv")
print("Saved: part15_rating_enhancement_summary.csv")


# =========================================================
# STEPS 16 AND 17 - RUN AFTER ALL PREVIOUS PROJECT STEPS
# This is reached by the ordinary command:
#   python group1_COMP262_Final.py
# =========================================================
if __name__ == "__main__":
    run_steps_16_17()
