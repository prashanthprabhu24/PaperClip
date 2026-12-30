# Word2Vec from Scratch & Cross-Lingual Translator (EN ↔ TA ↔ KN)

An end-to-end implementation of **Skip-gram with Negative Sampling (SGNS)** trained from scratch on full Wikipedia dumps for **English, Tamil, and Kannada**, followed by a **6-way word-level cross-lingual translator** built using a 2-matrix Orthogonal Procrustes hub and CSLS retrieval.

* **Repository:** [`PaperClip/Text Models/Word2Vec`](https://github.com/prashanthprabhu24/PaperClip/tree/main/Text%20Models/Word2Vec)
* **Trained Embeddings & Seed Dictionaries (Google Drive):** [Download Folder](https://drive.google.com/drive/folders/1uN327ec7bAwgIfwN9LCBRYJ8hN90mQik)
* **Hardware:** NVIDIA RTX 5050 GPU

---

## Papers & References

1. [Efficient Estimation of Word Representations in Vector Space (Mikolov et al., 2013)](https://arxiv.org/pdf/1301.3781)
2. [Exploiting Similarities among Languages for Machine Translation (Mikolov et al., 2013)](https://arxiv.org/pdf/1309.4168)
3. [Distributed Representations of Words and Phrases and their Compositionality (Mikolov et al., 2013)](https://arxiv.org/pdf/1310.4546)
4. [Loss in Translation: Learning Bilingual Word Mapping with a Retrieval Criterion — RCSLS (Joulin et al., 2018)](https://arxiv.org/pdf/1802.06893)
5. [Cross-Lingual Alignment / Non-Isomorphism (2019)](https://arxiv.org/pdf/1910.06241)

---

## Project Scope

### What's Done

* **Part A:** Train Word2Vec (SGNS) on English Wikipedia across multiple corpus scales, visualize embedding structure (t-SNE), benchmark against `word2vec-google-news-300`, analyze polysemy, and evaluate semantic correlation (WordSim-353 & SimLex-999).
* **Part B:** Independently train Word2Vec on **English, Tamil, and Kannada** Wikipedia dumps, compare their macro-geometry with PCA alignment, and build a **6-way word-level translator** (`EN ↔ TA ↔ KN`) using 2 orthogonal transformation matrices with English as the hub.

### Out of Scope

* Building downstream models on top of these word vectors
* Subword-enriched embeddings (e.g., FastText)
* Document-level embeddings (e.g., Doc2Vec)

---

## Part A: English Word2Vec

### Dataset

* **Source:** [`enwiki-latest-pages-articles-multistream.xml.bz2`](https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles-multistream.xml.bz2)
* **Compressed Size:** 25.3 GB (`.xml.bz2`)
* **Uncompressed Size:** 110 GB (`.xml`)
* **Cleaned Text Size:** 17.6 GB (XML tags removed, saved as 100 MB shards via `Dataset Collector.ipynb`)

### Corpus Scaling Runs

| Shards (100 MB each) | Total Tokens | Vocab Size | `MIN_COUNT` |
| :---: | :---: | :---: | :---: |
| **1** | 15,694,334 | 48,310 | 10 |
| **5** | 79,632,016 | 119,328 | 10 |
| **50** | 798,271,035 | 520,186 | 10 |
| **All (180)** | **2,809,374,368** | **685,391** | 30 |

### Model Configuration

```python
EMBED_DIM   = 300      # Paper standard embedding dimension
WINDOW_SIZE = 5        # Max context window radius C
NEG_SAMPLES = 5        # Number of negative samples k per pair
SUBSAMPLE_T = 1e-5     # Subsampling threshold t
EPOCHS      = 1
BATCH_SIZE  = 16384
LR_START    = 0.003    # SparseAdam (paper used 0.025 with single-pair SGD)
LR_END      = 1e-4
```

### Visualization (t-SNE, perplexity=20)

12 semantic categories were plotted across all four vocabulary scales (48,310 → 119,328 → 520,186 → 685,391 words):

* *Countries, Capitals, Royal titles, Verb forms, Animals, Fruits, Occupations, Emotions, Transportation, Musical instruments, Weather, Family relations.*

#### 48,310 words (1 shard)

![img0.png](images/img0.png)

#### 119,328 words (5 shards)

![img.png](images/img.png)

#### 520,186 words (50 shards)

![img_1.png](images/img_1.png)

#### 685,391 words (All 180 shards)

![img_2.png](images/img_2.png)

---

### Benchmark: Wikipedia Word2Vec vs. `word2vec-google-news-300`

Evaluated on the standard Mikolov word analogy benchmark ([`questions-words.txt`](https://raw.githubusercontent.com/tmikolov/word2vec/master/questions-words.txt)) — **19,544 questions across 14 categories**:

| Category | Questions |
| :--- | :---: |
| `capital-common-countries` | 506 |
| `capital-world` | 4,524 |
| `city-in-state` | 2,467 |
| `currency` | 866 |
| `family` | 506 |
| `gram1-adjective-to-adverb` | 992 |
| `gram2-opposite` | 812 |
| `gram3-comparative` | 1,332 |
| `gram4-superlative` | 1,122 |
| `gram5-present-participle` | 1,056 |
| `gram6-nationality-adjective` | 1,599 |
| `gram7-past-tense` | 1,560 |
| `gram8-plural` | 1,332 |
| `gram9-plural-verbs` | 870 |

#### Overall Analogy Accuracy

| Model | Total Questions | Top-1 Correct | Top-1 Accuracy | Top-5 Correct | Top-5 Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Wikipedia Word2Vec (Mine)** | 19,544 | 12,856 | **65.78%** | 15,831 | **81.00%** |
| **Google News Word2Vec (300d)** | 19,544 | 14,129 | **72.29%** | 16,646 | **85.17%** |

![img_3.png](images/img_3.png)

![img_4.png](images/img_4.png)

![img_5.png](images/img_5.png)

> **Observation:** Trained on a single epoch of Wikipedia on a consumer RTX 5050, our model came remarkably close to Google's pretrained 300d News embeddings—and even outperformed it on encyclopedic categories like `capital-common-countries` (94.1% vs. 83.2%) and `capital-world` (87.4% vs. 79.1%).

---

### Limitation: Polysemy (One Word, One Vector)

Word2Vec assigns a single vector per word regardless of how many meanings it has:

* **Bank:** financial institution vs. river bank
* **Apple:** fruit vs. technology company
* **Crane:** construction machine vs. bird
* **Bat:** flying mammal vs. sports equipment

#### Nearest Neighbors Across Vocab Scales

| Word | 48,310 words | 119,328 words | 520,186 words | 685,391 words |
| :--- | :--- | :--- | :--- | :--- |
| **`bank`** | `banks` (0.91), `banking` (0.83), `banknotes` (0.82), `financial` (0.79), `lending` (0.78) | `banks` (0.69), `banking` (0.63), `bundesbank` (0.60), `bceao` (0.59), `nederlandsche` (0.58) | `banks` (0.68), `grindlays` (0.59), `stanbic` (0.57), `hsbc` (0.57), `banking` (0.55) | `banks` (0.68), `banking` (0.65), `citibank` (0.62), `depositors` (0.60), `oaknorth` (0.60) |
| **`apple`** | `macintosh` (0.86), `pc` (0.85), `intel` (0.84), `microsoft` (0.84), `atari` (0.84) | `macintosh` (0.71), `iie` (0.67), `iphone` (0.65), `iigs` (0.65), `blackberry` (0.65) | `macintosh` (0.65), `ipad` (0.60), `blackberry` (0.60), `appleworks` (0.60), `visionos` (0.60) | `blackberry` (0.66), `iphone` (0.64), `ibook` (0.64), `airpods` (0.64), `macpaint` (0.64) |
| **`crane`** | `slick` (0.89), `buster` (0.89), `fallon` (0.87), `barb` (0.87), `wendt` (0.86) | `ichabod` (0.58), `fireman` (0.58), `lawnmower` (0.56), `trotting` (0.55), `frasier` (0.55) | `cranes` (0.62), `cleavant` (0.46), `derricks` (0.46), `rymes` (0.45), `gantry` (0.45) | `cranes` (0.67), `zpmc` (0.57), `leucogeranus` (0.53), `derricks` (0.53), `hopper` (0.53) |
| **`bat`** | `walks` (0.81), `batter` (0.81), `glove` (0.80), `balls` (0.80), `throws` (0.80) | `bats` (0.66), `batting` (0.58), `bunt` (0.56), `pitcher` (0.56), `batter` (0.56) | `bats` (0.66), `eumops` (0.60), `artibeus` (0.59), `phyllostomus` (0.58), `hipposideridae` (0.58) | `bats` (0.67), `uroderma` (0.66), `franqueti` (0.64), `scotorepens` (0.64), `capaccinii` (0.63) |

### Additional Evaluations

* **Spearman's Rank Correlation ($\rho$):** Evaluated cosine similarities against human-rated similarity/relatedness benchmarks (**WordSim-353** and **SimLex-999**) across all vocabulary scales to visualize diminishing returns.
* **Interactive 3D Explorer UI:** Accepts any query word, retrieves its top-10 nearest neighbors from the final embedding space, and plots them in an interactive 3D graph.

---

## Part B: Cross-Lingual Translator (English ↔ Tamil ↔ Kannada)

### Datasets

| Language | Source Dump | Compressed | Uncompressed XML | Cleaned Text | Shards (100 MB) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Tamil (`ta`)** | [`tawiki-latest-pages-articles-multistream.xml.bz2`](https://dumps.wikimedia.org/tawiki/latest/tawiki-latest-pages-articles-multistream.xml.bz2) | 277 MB | 1.97 GB | 775 MB | 8 |
| **Kannada (`kn`)** | [`knwiki-latest-pages-articles-multistream.xml.bz2`](https://dumps.wikimedia.org/knwiki/latest/knwiki-latest-pages-articles-multistream.xml.bz2) | 115 MB | 763 MB | 416 MB | 5 |

### Training Configuration (Tamil & Kannada)

```python
EMBED_DIM   = 300
WINDOW_SIZE = 5
NEG_SAMPLES = 10
SUBSAMPLE_T = 1e-5     # Tamil (1e-4 for Kannada)
EPOCHS      = 5
BATCH_SIZE  = 16384
LR_START    = 0.003
LR_END      = 1e-4
```

### Tamil Sample Results

**Nearest Neighbors**

* `'அரசன்'` (king): `மன்னன்` (0.8430), `இவன்` (0.8267), `இவனே` (0.8153), `அழைக்கப்பட்டான்` (0.8086), `இவனும்` (0.8054)
* `'இசை'` (music): `இசையை` (0.7919), `இசையையும்` (0.7727), `ஜாஸ்` (0.7260), `மெல்லிசை` (0.7235), `இசையும்` (0.7104)
* `'தண்ணீர்'` (water): `தண்ணீரைக்` (0.7752), `தண்ணீரைத்` (0.7525), `நீர்` (0.7477), `தண்ணீரைப்` (0.7383), `நீரை` (0.7268)
* `'சென்னை'` (Chennai): `சென்னையின்` (0.6986), `எழும்பூர்` (0.6746), `மெட்ராஸ்` (0.6672), `மதராசு` (0.6569), `சென்னைக்` (0.6468)

**Analogies**

* `ஆண் : அரசன் :: பெண் : ?` → `மன்னன்` (0.6607), `என்பவன்` (0.6581), `இவனே` (0.6513)
* `பிரான்ஸ் : பாரிஸ் :: இந்தியா : ?` → `இன்டர்நேஷனல்` (0.5249), `மிஸ்` (0.5005), `பெமினா` (0.4989)
* `இந்தியா : ரூபாய் :: அமெரிக்கா : ?` → **`டாலர்கள்` (0.6318)**, **`டாலர்` (0.6050)**, `ரூ` (0.6031)

### Kannada Sample Results

**Nearest Neighbors**

* `'ರಾಜ'` (king): `ರಾಜಕುಮಾರ` (0.6885), `ರಾಜನಾದ` (0.6807), `ದೊರೆ` (0.6617), `ರಾಜನಾಗಿ` (0.6556), `ರಾಜನ` (0.6461)
* `'ಸಂಗೀತ'` (music): `ಸಂಗೀತವನ್ನು` (0.7010), `ಸಂಗೀತದ` (0.6859), `ಗಾಯನ` (0.6596), `ಸಂಗೀತಕ್ಕೆ` (0.6080), `ಸಂಗೀತವನ್ನೂ` (0.6014)
* `'ನೀರು'` (water): `ನೀರನ್ನು` (0.7612), `ನೀರಿನ` (0.6925), `ಕುಡಿಯುವ` (0.6516), `ನೀರಿಗೆ` (0.6476), `ನೀರಿನಿಂದ` (0.6110)
* `'ಬೆಂಗಳೂರು'` (Bengaluru): `ಬೆಂಗಳೂರಿನ` (0.6257), `ಹುಬ್ಬಳ್ಳಿ` (0.5979), `ಮುಂಬೈ` (0.5963), `ಪುಣೆ` (0.5835), `ದಾವಣಗೆರೆ` (0.5767)

**Analogies**

* `ಪುರುಷ : ರಾಜ :: ಮಹಿಳೆ : ?` → `ರಾಜಕುಮಾರ` (0.4957), **`ರಾಜಕುಮಾರಿ` (0.4826)**, `ರಾಜನು` (0.4727)
* `ಫ್ರಾನ್ಸ್ : ಪ್ಯಾರಿಸ್ :: ಭಾರತ : ?` → **`ದೆಹಲಿಯಲ್ಲಿ` (0.4661)**, **`ನವದೆಹಲಿ` (0.4611)**, **`ನವದೆಹಲಿಯಲ್ಲಿ` (0.4504)**
* `ಭಾರತ : ರೂಪಾಯಿ :: ಅಮೆರಿಕ : ?` → **`ಡಾಲರ್` (0.5890)**, `ರೂಪಾಯಿಗಳು` (0.5193), **`ಡಾಲರುಗಳ` (0.5133)**

---

### Geometric Isomorphism (English vs. Tamil vs. Kannada)

![img_6.png](images/img_6.png)
When projected to 2D with PCA and aligned via Orthogonal Procrustes, all three independently trained spaces exhibit remarkably similar macro-geometry:

* **Numbers (`0–9`):** `zero` / `பூஜ்யம்` / `ಸೊನ್ನೆ` and `one` / `ஒன்று` / `ಒಂದು` sit as isolated outliers in all three spaces, while `two`–`nine` form a tight counting arc.
* **Animals:** `bird` and `fish` separate cleanly from land mammals across all three languages; wild animals (`tiger`, `lion`, `elephant`) and domestic/farm animals (`cow`, `pig`, `dog`, `cat`, `horse`) form matching sub-clusters.

---

### Alignment Strategy: 2-Matrix Orthogonal Hub + CSLS

Instead of training 6 separate transformation matrices, we learn **2 strictly orthogonal matrices** ($W_{\text{ta}\to\text{en}}$ and $W_{\text{kn}\to\text{en}}$) using **English as the shared hub**. Because an orthogonal matrix satisfies $W^{-1} = W^T$, we get **all 6 translation directions** immediately:

| Direction | Mapping |
| :--- | :--- |
| **TA → EN** | $x_{\text{ta}} W_{\text{ta}\to\text{en}}^T$ |
| **EN → TA** | $x_{\text{en}} W_{\text{ta}\to\text{en}}$ |
| **KN → EN** | $x_{\text{kn}} W_{\text{kn}\to\text{en}}^T$ |
| **EN → KN** | $x_{\text{en}} W_{\text{kn}\to\text{en}}$ |
| **TA → KN** (2-hop pivot) | $x_{\text{ta}} W_{\text{ta}\to\text{en}}^T W_{\text{kn}\to\text{en}}$ |
| **KN → TA** (2-hop pivot) | $x_{\text{kn}} W_{\text{kn}\to\text{en}}^T W_{\text{ta}\to\text{en}}$ |

* **Preprocessing:** L2 normalization → Mean-centering → Re-normalization.
* **Retrieval:** Cross-Domain Similarity Local Scaling (**CSLS**, $k=10$) to mitigate hubness.
* **Seed Dictionaries:** Parsed from `tdulcet/compact-dictionaries` (`30,255` TA–EN pairs and `4,361` KN–EN pairs, 80/20 train/test split). Hosted on [Google Drive](https://drive.google.com/drive/folders/1uN327ec7bAwgIfwN9LCBRYJ8hN90mQik).

### Sample 6-Way Translations

| Direction | Query | Top-3 Predictions (CSLS Score) |
| :--- | :--- | :--- |
| **EN → TA** | `king` | 1\. `அரசன்` (0.0580), 2. `அரசாண்டான்` (0.0468), 3. `மன்னனின்` (0.0449) |
| **TA → EN** | `அரசன்` | 1\. `king` (0.0580), 2. `kingly` (-0.0643), 3. `vanquished` (-0.0896) |
| **EN → KN** | `king` | 1\. `ರಾಜಕುಮಾರ` (0.0742), 2. `ಪಟ್ಟಾಭಿಷೇಕದ` (0.0160), 3. `ರಾಜಮನೆತನಕ್ಕೆ` (0.0039) |
| **KN → EN** | `ರಾಜ` | 1\. `king` (-0.0396), 2. `prince` (-0.0576), 3. `crown` (-0.0732) |
| **TA → KN** *(zero-shot pivot)* | `தண்ணீர்` | 1\. `ಕುಡಿಯುವ` (0.0030), 2. `ಕುಡಿಯಲು` (-0.0073), 3. `ನೀರು` (-0.0135) |
| **KN → TA** *(zero-shot pivot)* | `ನೀರು` | 1\. `நீர்` (0.0119), 2. `தண்ணீர்` (-0.0135), 3. `நீரை` (-0.0447) |

### Quantitative Evaluation (Held-Out 20% Test Split)

| Direction | Eval Pairs ($n$) | P@1 | P@5 | P@10 |
| :--- | :---: | :---: | :---: | :---: |
| **TA → EN** | 1,000 | 5.80% | 11.90% | 16.60% |
| **EN → TA** | 1,000 | 5.90% | 11.00% | 13.50% |
| **KN → EN** | 593 | **7.42%** | **19.73%** | **25.97%** |
| **EN → KN** | 702 | **7.12%** | **16.24%** | **21.51%** |

---

## Repository Contents

* `Dataset Collector.ipynb` — Streams and cleans Wikipedia `.xml` dumps into 100 MB shards.
* `Word2Vec_wiki.ipynb` — Full PyTorch SGNS training pipeline for English, Tamil, and Kannada.
* `Evals English Embedding.ipynb` — Analogy benchmarks (`questions-words.txt`), t-SNE plots, polysemy checks, and Spearman correlations.
* `Translator.ipynb` — 3-way PCA alignment plots, Orthogonal Procrustes hub training, CSLS translation, and P@k evaluation.
* `assets/` — All exported PNG charts and visualizations (`tsne_48k.png`, `tsne_119k.png`, `tsne_520k.png`, `tsne_685k.png`, `analogy_overall.png`, `analogy_top1_by_category.png`, `analogy_top5_by_category.png`, `en_ta_kn_pca.png`).