# ClaimLens
**Explainable Fake News Detection Using Hybrid Statistical and Neural NLP Models**

Yash Rajesh Salot · Statistical Natural Language Processing · Guided by Dr. Shashikant Radke

Open **index.html** from the extracted folder in a modern browser. The trained model runs offline. No account, server, build tool or API key is needed. Keep model.js and engine.js beside the page.

![Browser demonstration](demo.png)

## Try a controlled edit

1. Analyze the sample statement about transport spending.
2. Change “doubled” to “never doubled” and run the analysis again.
3. Compare the word and character scores. Remove the top-ranked word and compare the new score with the original minus its displayed effect. Allow for rounding.

A score of at least 0.50 suggests review. The score measures resemblance to lower-rated US political statements. It cannot establish truth, intent, or evidence. Never use it alone to moderate content. The five strongest effects are sensitivity tests. A deletion can change the meaning of a sentence.

## How it works

- Word TF-IDF over unigrams and bigrams feeds logistic regression.
- Within-word character TF-IDF over 3–5 characters feeds a 32-unit ReLU multilayer perceptron.
- Validation macro-F1 selected 75% word score and 25% neural score from three mixtures.
- Each whitespace token is deleted once. The signed change equals the original score minus the edited score. The app orders changes by absolute magnitude.

## Reproduce the experiment

From the repository root using Python 3.12, create and activate an isolated environment. On Windows use .venv\\Scripts\\activate in Command Prompt for the activation step.

~~~sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
python audit.py
node test.js
~~~

Training needs internet for the first download. The [LIAR mirror](https://github.com/thiagorainmaker77/liar_dataset) supplies train.tsv, valid.tsv and test.tsv. If the mirror is unavailable, place the original matching files here. The script verifies checksums.txt before training. Raw data is excluded from this repository. Consult the source's terms before redistributing data.

Training overwrites model.js and predictions.csv. The included metrics.txt records the reference run. The matrix rows are actual classes 0 and 1, columns predicted classes 0 and 1. Each metric vector follows the table below. The two deletion averages are maximum absolute change and random absolute change. Use Node 20+ for test.js. Without test.tsv it runs smoke tests. With test.tsv it also compares all 1,013 browser predictions against Python. The smoke test fixes a reference score, so a different model may require a new fixture after checking parity. Numerical differences are possible across platforms.

## Evaluation

[Wang, ACL 2017, LIAR](https://aclanthology.org/P17-2067/) provides six labels. This experiment groups pants-fire, false and barely-true as 1, mostly-true and true as 0, and excludes half-true. The results are specific to this binary task. Training used 8,146 claims and validation used 1,036. Three exact text matches were removed from the filtered test set, leaving 1,013.

| Model | Accuracy | Precision | Recall | F1 (1) | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Majority | .5469 | .5469 | 1.0000 | .7071 | .3535 |
| Word logistic | .6436 | .6510 | .7509 | .6974 | .6320 |
| Character MLP | .6012 | .6354 | .6354 | .6354 | .5976 |
| Hybrid | .6278 | .6545 | .6769 | .6655 | .6231 |

The hybrid repaired 70 linear mistakes and introduced 86. The paired bootstrap 95% interval for the accuracy difference spans −4.05 to +0.89 percentage points. The MLP reached its 100-epoch limit before convergence. This single run does not establish a hybrid advantage. Exact matching leaves paraphrases and repeated speakers. Scores are uncalibrated. Testing on other languages, topics and full articles is still needed.

## GitHub

Create a repository and upload the extracted project contents with index.html at the root. Include the trained model and the demo image. To serve the demo as a static website, select the main branch and root folder as the GitHub Pages publishing source. Keep private coursework and raw data outside the repository.
