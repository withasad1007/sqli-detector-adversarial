# Breaking and Defending an ML-Based SQL Injection Detector

A small experiment in adversarial machine learning: I trained a machine learning model to detect SQL injection in web form inputs, attacked it with simple obfuscation tricks, defended it, and then tested it on inputs from a real point-of-sale system I built.

**Author:** Asad Khan · BS Computer Science, University of Swat (2024)

---

## Why I built this

I run [AK Mandix](https://akmandix.com), a multi-tenant point-of-sale system for small shops in Pakistan. While securing it, I wanted to know two things:

1. Can a machine learning model reliably detect SQL injection in user inputs?
2. How easily can an attacker fool such a model, and what does it cost to defend it?

## Summary of findings

| Finding | Result |
|---|---|
| Accuracy on the standard test set | **99.5%** |
| Attacks that slipped through after URL encoding | **99.5%** |
| Attacks that slipped through after replacing spaces with SQL comments | **82.9%** |
| Evasion after adding input normalization | **~1.1%** for every trick |
| Evasion after adversarial training | **under 1%** for every trick |
| False alarms on the standard test set | 3 of ~3,875 normal inputs (**0.08%**) |
| False alarms on realistic shop inputs | 3–5 of 60 (**5–8%**) |

**Main lessons:**

- **High accuracy is not the same as security.** A model with 99.5% accuracy was fooled 99.5% of the time by a simple encoding trick.
- **Normalization was the best defence for this use case.** It reduced evasion to about 1% without adding any false alarms.
- **Defences have a cost.** Adversarial training blocked slightly more attacks but also flagged more legitimate shop inputs.
- **Benchmark scores can hide real problems.** On realistic shop inputs the false alarm rate was about 60 times higher than on the benchmark test set, because the training data did not look like my users' data (distribution shift).

---

## Dataset

- **Training and test data:** the public Kaggle "SQL Injection Dataset" (≈30,900 inputs; label 1 = attack, label 0 = normal). After removing 166 duplicates, 30,753 rows were used: 24,602 for training and 6,151 for testing (stratified 80/20 split).
- **My own samples (`my_samples.csv`):** 60 normal inputs of the kind shopkeepers type into a POS system: product names, prices, quantities, phone numbers, Roman Urdu and Urdu text, and about 20 "tricky" inputs that contain SQL-like words or characters but are innocent (for example `order 5 or 6 units`, `O'Brien Traders`, `50% off`).

> A first attempt used a larger dataset (~3.6M rows). Exploring it showed that its labels described whole requests rather than single inputs, so many rows labelled "attack" contained no attack. I switched to the smaller, cleaner dataset.

## Model

- **Features:** TF-IDF over character n-grams (1–4 characters), lowercase, up to 50,000 features
- **Classifier:** Logistic Regression
- **Library:** scikit-learn

Character n-grams let the model pick up attack fragments such as `' or`, `--` and `union` without any hand-written rules.

---

## Experiment 1: Baseline

| | Predicted normal | Predicted attack |
|---|---|---|
| **Actually normal** | 3,872 | 3 |
| **Actually attack** | 28 | 2,248 |

Accuracy 99.5%, attack precision 1.00, attack recall 0.99.

**Looking at the 28 missed attacks** showed two different problems:

- **Label noise:** some "attacks" in the dataset are just single words or numbers (`a`, `v`, `desc`, `asc`, `28%`). The model is arguably right about these.
- **Real evasion:** some attacks were disguised, for example `/**/or/**/1/**/=/**/1` (comments instead of spaces), `'sel' || 'ect us' || 'er'` (keyword splitting), a hex-encoded `waitfor delay` payload, and `&apos; OR` (HTML-encoded quote).

## Experiment 2: Evasion (attacking my own model)

I took the 2,248 attacks the model caught and disguised them with seven tricks that change how an attack looks without changing its intent.

| Trick | Example change | Evasion rate |
|---|---|---|
| URL encoding | `'` → `%27`, space → `%20` | **99.5%** |
| Comments instead of spaces | `or 1=1` → `or/**/1=1` | **82.7%** |
| Random case + comments | `select` → `sElEcT/**/` | **82.7%** |
| Tabs/newlines instead of spaces | space → `\t` or `\n` | 10.4% |
| HTML-encoded quotes | `'` → `&apos;` | 2.9% |
| Random case | `select` → `sElEcT` | 0.0% |
| MySQL versioned comments | `union` → `/*!union*/` | 0.0% |

**Why:** the model does not understand SQL. It learned surface patterns such as `" or "` and `" from "`, which depend on spaces. Replacing or encoding those characters removes the patterns. Random case had no effect because the model already lowercases its input.

> **Limitation:** the tricks are applied automatically, and not every disguised string would still work against every database (for example, `/*!...*/` is MySQL-specific and URL encoding only works if the application decodes input). Checking that adversarial examples remain *functional* is an important next step.

## Experiment 3: Defences

I compared four versions of the model, measuring evasion on all 2,276 test attacks.

1. **Normalization:** before classification, URL-decode and HTML-decode the input (repeatedly), turn SQL comments into spaces (keeping the keyword inside MySQL `/*!...*/` comments), lowercase, and collapse whitespace.
2. **Adversarial training:** add 36,408 disguised attacks to the training data, generated with four of the tricks. **URL encoding was deliberately left out** to test whether the defence generalizes to a trick the model never saw.

**Evasion rate % (lower is better):**

| Trick | A. Original | B. + Normalization | C. + Adversarial training | D. Both |
|---|---|---|---|---|
| Random case | 1.2 | 1.1 | 0.7 | 0.7 |
| Comments instead of spaces | 82.9 | 1.1 | 0.5 | 0.7 |
| URL encoding *(unseen in C)* | 99.5 | 1.1 | 0.7 | 0.7 |
| HTML-encoded quotes | 4.1 | 1.1 | 0.6 | 0.7 |
| Tabs/newlines | 12.7 | 1.1 | 0.6 | 0.7 |
| MySQL versioned comments | 1.3 | 1.1 | 0.5 | 0.7 |
| Random case + comments | 82.9 | 1.1 | 0.5 | 0.7 |

**Clean test performance (no disguises):**

| Version | Accuracy | False alarms | Missed attacks |
|---|---|---|---|
| A. Original | 99.50% | 3 | 28 |
| B. + Normalization | 99.54% | 3 | 25 |
| C. + Adversarial training | 99.71% | 3 | 15 |
| D. Both | 99.69% | 4 | 15 |

## Experiment 4: Realistic shop inputs

| Version | False alarms (out of 60) |
|---|---|
| A. Original | 3 (5.0%) |
| B. + Normalization | 3 (5.0%) |
| C. + Adversarial training | 4 (6.7%) |
| D. Both | 5 (8.3%) |

**Inputs that were wrongly flagged, and the likely reason:**

| Input | Attack score (A → D) | Likely reason |
|---|---|---|
| `موبائل کور` (Urdu) | 1.00 → 1.00 | Almost no Urdu in the training data; the model is guessing (the other Urdu input was not flagged) |
| `order 5 or 6 units` | 0.67 → 0.93 | `or` between numbers resembles the `' or 1=1` tautology |
| `2,500` | 0.72 → 0.92 | Comma-separated digits resemble `union select 1,2,3` |
| `Rs. 45000` | 0.36 → 0.61 | Became suspicious only after adversarial training |
| `21" LED TV` | 0.30 → 0.52 | A double quote is often used to break out of SQL strings |

**Interpretation:** the model learned shortcuts (quotes, `or` near numbers, digit–comma patterns), not meaning, and it is unreliable on text unlike its training data. The adversarially trained versions were more suspicious of unusual-looking but legitimate inputs.

---

## What this means in practice

An ML detector should **not** be the main protection against SQL injection. The correct primary defence is **prepared statements (parameterized queries)**, which AK Mandix should use regardless. A detector like this is more useful as a **monitoring layer** that logs and alerts on suspicious inputs. With a 5–8% false alarm rate on realistic inputs, it should alert rather than block.

## Limitations and future work

- Test functional validity of adversarial examples against a real database.
- Use adaptive attacks (an attacker who knows the defence), not only fixed tricks.
- Reduce false alarms with domain adaptation: add a larger set of real POS inputs (including Urdu and prices) to training, and evaluate on a separate held-out set.
- Compare with other models (for example a small neural network) and with rule-based web application firewalls.
- Larger and more diverse samples; 60 inputs is enough to show the problem but not to measure it precisely.

---

## How to run

```bash
python -m venv venv
venv\Scripts\activate          # Windows  (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
```

Download the Kaggle SQL Injection Dataset and save it as `dataset.csv` in this folder. The realistic shop inputs are already included in `my_samples.csv`. Then run:

| Script | What it does |
|---|---|
| `explore.py` | Explore the dataset (size, labels, examples) |
| `train.py` | Train the baseline model and save `sqli_model.joblib` |
| `show_missed.py` | List missed attacks and false alarms with attack scores |
| `evade.py` | Disguise caught attacks with 7 tricks and measure evasion |
| `defend.py` | Train versions A–D and compare evasion and false alarms |
| `check_samples.py` | Show which shop inputs each version flags, with scores |

## Tools

Python, pandas, scikit-learn, joblib.
