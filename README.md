---
title: Financial Sentiment Analyzer
---
# DEMO 
https://drive.google.com/drive/folders/1XYgB_7EG4C6QjbeLWdNv9hikV6sRgUxF?usp=sharing

# Financial Sentiment Analyzer

**NLP Course Project**  
**Live Demo:**(https://huggingface.co/spaces/kimoking/nlptest)  
**Models:** Naive Bayes (TF-IDF) | Logistic Regression (TF-IDF) | RoBERTa + LoRA  
**Datasets:** Twitter Financial News Sentiment + nickmuchi/financial-classification
https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment
https://huggingface.co/datasets/nickmuchi/financial-classification
---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Usage](#2-usage)
3. [Documentation](#3-documentation)
4. [Contributions](#4-contributions)
5. [Limitations](#5-limitations)

---

## 1. Introduction

The Financial Sentiment Analyzer is an interactive web application that automatically classifies financial news headlines and paragraphs as **Bullish** (positive outlook), **Bearish** (negative outlook), or **Neutral**. It is designed for students, researchers, and finance enthusiasts who want to quickly understand the sentiment of financial text without reading each article manually.

The system is powered by three different Natural Language Processing (NLP) models of increasing sophistication, allowing users to directly compare how a simple rule-based approach differs from a state-of-the-art transformer model. The application also extracts stock ticker symbols from input text, identifying which companies are mentioned.

The app was trained on over 14,000 real financial news sentences and tweets, merged from two publicly available datasets. The best-performing model — RoBERTa fine-tuned with LoRA — achieves **81% accuracy** on unseen test data, outperforming classical baselines by 7 percentage points.

### What the System Does

- Classifies any financial headline or paragraph into Bullish, Bearish, or Neutral
- Extracts and identifies stock tickers from input text (e.g. AAPL, TSLA, NVDA)
- Compares all three models side-by-side on the same input
- Breaks down long paragraphs sentence-by-sentence to show where sentiment shifts
- Runs batch analysis on multiple headlines at once

---

## 2. Usage

### Running the Demo

The application is hosted on HuggingFace Spaces and requires no installation. Open a browser and navigate to:

```
https://huggingface.co/spaces/kimoking/nlptest
```

The app loads automatically within a few seconds. No login or account is required.

---

### Tab 1 — Single Headline

Type or paste any financial headline into the text box and click **Analyze**. The result panel on the right displays the predicted sentiment label, confidence score, and any stock tickers detected. Use the **Active Model** dropdown to switch between all three approaches.

**Example input:**
```
Apple reported record quarterly earnings, beating analyst expectations by 12%
```
**Example output:** Bullish — 91.2% confidence — Tickers: AAPL

---

### Tab 2 — Batch Analysis

Paste multiple headlines, one per line, and click **Analyze All**. Results appear in a table with sentiment, confidence, and tickers for each headline.

**Example input:**
```
Apple reported record quarterly earnings, beating analyst expectations by 12%
Tesla shares fell sharply after missing delivery targets for the third consecutive quarter
The Federal Reserve held interest rates steady amid ongoing inflation concerns
NVIDIA announces a landmark partnership with Microsoft for next-generation AI chip supply
Oil prices dropped significantly as OPEC signaled a possible increase in production output
Goldman Sachs upgraded AMZN to a buy rating, citing strong AWS growth projections
```

---

### Tab 3 — Model Comparison

Enter a headline and click **Compare All Models** to see all three models run simultaneously. The side-by-side cards make disagreements immediately visible. The evaluation results table below shows the test set performance of each model.

**Example showing model disagreement:**
```
apple had bad earning
```
- Naive Bayes: Bullish 42.8% (incorrect)
- Logistic Regression: Bullish 52.9% (incorrect)
- RoBERTa + LoRA: Bearish 87.4% (correct)

---

### Tab 4 — Sentence Breakdown

Paste a full paragraph and click **Break Down**. Each sentence is scored individually and color-coded by sentiment, making it easy to see where the tone shifts.

**Example input:**
```
Microsoft reported strong third-quarter results, with revenue growing 17% year-over-year.
Azure revenue surged 29%, significantly beating analyst expectations. However, the company
warned that macroeconomic headwinds could pressure margins in coming quarters. Despite these
concerns, Microsoft raised its full-year guidance, signaling confidence in sustained growth.
```
**Example output:** Sentence 1 Bullish 82% | Sentence 2 Bullish 91% | Sentence 3 Bearish 74% | Sentence 4 Bullish 88%

---

## 3. Documentation

### 3.1 Datasets

#### Dataset 1: Twitter Financial News Sentiment

- **Source:** `zeroshot/twitter-financial-news-sentiment` on HuggingFace
- **Size:** 9,543 training samples
- **Collection:** Scraped from Twitter, labeled by financial domain experts
- **Labels:** Bearish (0), Bullish (1), Neutral (2)
- **Style:** Informal, short-form social media language
- **Class distribution:** Neutral 64.8% | Bullish 20.1% | Bearish 15.1%

#### Dataset 2: nickmuchi/financial-classification

- **Source:** `nickmuchi/financial-classification` on HuggingFace
- **Size:** 4,551 training samples
- **Collection:** Formal financial news headlines
- **Labels:** Bearish (0), Bullish (1), Neutral (2)
- **Style:** Formal, longer-form news language

#### Merged Dataset

Both datasets were merged after remapping to a unified label schema (0=Bearish, 1=Neutral, 2=Bullish), shuffled, and split 80/10/10 using stratified sampling:

| Split | Samples |
|-------|---------|
| Train | 11,275 |
| Validation | 1,409 |
| Test | 1,410 |
| **Total** | **14,094** |

Final class distribution after merge: Neutral 52.9% | Bullish 32.6% | Bearish 14.5%

---

### 3.2 Models

#### Approach 1 — Naive Bayes with TF-IDF (Baseline)

A `MultinomialNB` classifier trained on TF-IDF bigram features. TF-IDF represents each text as a sparse vector of word importance scores. Naive Bayes assumes conditional independence between features, making it fast to train but unable to capture word order or context. 

#### Approach 2 — Logistic Regression with TF-IDF

A `LogisticRegression` classifier (lbfgs solver, C=1.0, max_iter=1000) on the same TF-IDF features. Logistic Regression learns a linear decision boundary and generally outperforms Naive Bayes when features are correlated. 

#### Approach 3 — RoBERTa with LoRA Fine-tuning (Final Model)

RoBERTa is a transformer model with 12 layers, 768 hidden dimensions, and 125M total parameters. Pre-trained on 160GB of text using masked language modeling. Unlike TF-IDF, it encodes full sentence context through self-attention, allowing it to understand negation, sarcasm, and domain-specific phrasing.

LoRA  fine-tuning was applied to the query and value projection matrices with rank r=8 and alpha=32, making only **887,811 parameters trainable** out of 125.5M total (0.7%). Training was performed for 3 epochs on an **H100 GPU** with batch size 64, fp16 precision, and took approximately **17 seconds**.

---

### 3.3 Experiment Results

| Model | Accuracy | Weighted F1 | Bearish F1 | Neutral F1 | Bullish F1 |
|-------|----------|-------------|------------|------------|------------|
| Naive Bayes (TF-IDF) | 74.0% | 0.72 | 0.46 | 0.80 | 0.71 |
| Logistic Regression (TF-IDF) | 74.0% | 0.73 | 0.51 | 0.81 | 0.70 |
| **RoBERTa + LoRA** | **81.0%** | **0.82** | **0.79** | **0.83** | **0.80** |

---

### 3.4 System Pipeline

```
User Input 
       |
       v
 Ticker Extractor
  - Pass 1: regex match uppercase symbols against S&P 500 list
  - Pass 2: company name dictionary lookup (e.g. "NVIDIA" -> NVDA)
       |
       v
 Selected Model
  - Classical: TF-IDF vectorize -> classifier predict_proba
  - RoBERTa:   tokenize (max 128 tokens) -> LoRA model -> softmax
       |
       v
 Class Calibration
  - Apply weights [1.4, 0.6, 1.2] for [Bearish, Neutral, Bullish]
  - Corrects for training class imbalance (53% Neutral)
       |
       v
 Gradio HTML Output
  - Sentiment label + confidence score + ticker badges
```


## 4. Contributions

**Dataset merging:** Two datasets with different label schemas and text styles (formal news vs. informal Twitter) were merged and normalized into a unified three-class schema, improving model generalization across both formal and informal financial language.

**LoRA fine-tuning of RoBERTa on financial text:** RoBERTa-base was fine-tuned on the merged financial dataset using LoRA adapters, achieving efficient domain adaptation with only 0.7% trainable parameters. This makes the model significantly more accurate than the general-purpose base model on financial sentiment.

**Three-tier model comparison UI:** Rather than deploying a single model, the app exposes all three approaches simultaneously so users can directly observe where classical models fail and transformers succeed, for example correctly classifying negation patterns that confuse TF-IDF models.

**Post-hoc class calibration:** A calibration layer was added at inference time using inverse-frequency weights [1.4, 0.6, 1.2] to correct for the class imbalance in the training data, preventing the model from defaulting to Neutral on ambiguous inputs.

---

## 5. Limitations

### Class Imbalance

The merged training dataset is imbalanced: Neutral 52.9%, Bullish 32.6%, Bearish 14.5%. Despite post-hoc calibration, the model still performs weakest on Bearish text (F1 = 0.79 vs 0.83 for Neutral). A weighted cross-entropy loss during training would be a better long-term fix.

### Real Failure Examples from the Test Set

The following are actual examples where RoBERTa predicted incorrectly on the held-out test set:
**1. Implicit negativity without explicit negative words**
```
Text:      For the global oil market, the coronavirus epidemic couldn't have hit a worse place
True:      Bearish
Predicted: Neutral
```

**2. Misleading positive framing of bad news**
```
Text:      Raw materials prices have surged in the past year, fueled in part because of the rapid industrialization of China
True:      Bearish
Predicted: Bullish
```
**3. Ironic or indirect bearish signals**
```
Text:      Introducing Lannett Company (NYSE:LCI), The Stock That Tanked 80%
True:      Bearish
Predicted: Bullish
```
### Short and Ambiguous Text

Very short inputs (under 5 words) often produce low-confidence predictions due to insufficient context. "Apple earnings" without any qualifier is ambiguous and may be misclassified. Users should provide complete sentences for best results.

---

