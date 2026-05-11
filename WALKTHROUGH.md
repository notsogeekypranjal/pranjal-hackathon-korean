# Walkthrough — Resume Matching Engine

This document explains every step of the solution in detail.

---

## Step 1 — Skill Normalization

**Goal:** Convert raw, noisy skill strings into clean canonical skill names.

**Process:**
1. Split the raw skill string on commas
2. Strip whitespace and convert to lowercase
3. Look up each token in `SKILL_ALIASES`
4. Keep only tokens that exist in the alias map — discard everything else

**Example:**

| Raw Input | After Lowercase + Split | After Alias Mapping |
|-----------|------------------------|---------------------|
| `"Pyhton, MachineLearning, Deep-learning, matplotlib"` | `pyhton, machinelearning, deep-learning, matplotlib` | `python, machine_learning, deep_learning, data_visualization` |

**Key typos handled:**
- `Pyhton` → `python`
- `MachineLearning` → `machine_learning`
- `JavaScrpit` → `javascript`
- `kubernates` → `kubernetes`
- `Algoritms` → `algorithms`
- `TypeScrpit` → `typescript`
- `matplotlib` → `data_visualization` (alias)
- `tableau` → `data_visualization` (alias)

---

## Step 2 — Deduplication

**Goal:** Each canonical skill should appear at most once per resume.

**Why it matters:** Sneha Patel has both `data-viz` and `matplotlib` in her raw skills. Both map to `data_visualization`. After deduplication, `data_visualization` is counted only once — otherwise TF calculation would be wrong.

**Result after normalization + dedup:**

| Candidate | Normalized Skills |
|-----------|------------------|
| Arjun Sharma | python, machine_learning, sql, pandas, numpy, deep_learning |
| Priya Nair | javascript, react, nodejs, mongodb, rest_api, html_css |
| Rahul Gupta | java, spring_boot, mysql, microservices, docker, kubernetes |
| Sneha Patel | python, tensorflow, keras, nlp, bert, data_visualization |
| Vikram Singh | cpp, algorithms, data_structures, competitive_programming, python |
| Ananya Krishnan | javascript, vue, python, flask, postgresql, aws, ci_cd |
| Karan Mehta | python, machine_learning, xgboost, feature_engineering, sql, data_visualization |
| Deepika Rao | java, android, kotlin, firebase, rest_api, ui_ux, figma |
| Aditya Kumar | react, typescript, graphql, redux, tailwind, nodejs, jest |
| Meera Iyer | python, r, statistics, machine_learning, regression, clustering, data_visualization |

---

## Step 3 — Vocabulary Construction

**Goal:** Build a single shared vocabulary from **resume skills only** (not JD skills).

**Process:**
- Collect all unique canonical skills across all 10 resumes
- Sort alphabetically
- This fixed ordering is used for all vectors

**Vocabulary (48 terms):**

```
algorithms, android, aws, bert, ci_cd, clustering, competitive_programming,
cpp, data_structures, data_visualization, deep_learning, docker,
feature_engineering, figma, firebase, flask, graphql, html_css, java,
javascript, jest, keras, kotlin, kubernetes, machine_learning, microservices,
mongodb, mysql, nlp, nodejs, numpy, pandas, postgresql, python, r, react,
redux, regression, rest_api, spring_boot, sql, statistics, tailwind,
tensorflow, typescript, ui_ux, vue, xgboost
```

> **Note:** Skills like `pytorch` and `redis` appear in JDs but not in any resume — so they are NOT in the vocabulary. This is correct per the problem spec.

---

## Step 4 — TF-IDF Vector Construction

**Goal:** Represent each resume as a numerical vector capturing skill importance.

### Formula

```
TF(skill, resume)  = 1 / N
    where N = total unique skills in that resume

IDF(skill)         = ln( 10 / df(skill) )
    where df(skill) = number of resumes containing that skill
    Total resumes = 10, natural log, NO smoothing

TF-IDF = TF × IDF
```

### Why TF = 1/N?

After deduplication every skill appears exactly once per resume, so `count = 1` always.  
Therefore `TF = count / N = 1 / N`.

### IDF Intuition

- A skill appearing in only 1 resume → `IDF = ln(10/1) = 2.303` (very rare, high weight)
- A skill appearing in 5 resumes → `IDF = ln(10/5) = 0.693` (common, lower weight)
- A skill appearing in all 10 resumes → `IDF = ln(10/10) = 0` (universal, no weight)

### Document Frequency Table

| Skill | df | IDF |
|-------|----|-----|
| python | 6 | 0.511 |
| machine_learning | 3 | 1.204 |
| java | 2 | 1.609 |
| javascript | 2 | 1.609 |
| sql | 2 | 1.609 |
| data_visualization | 3 | 1.204 |
| rest_api | 2 | 1.609 |
| nodejs | 2 | 1.609 |
| react | 2 | 1.609 |
| deep_learning | 1 | 2.303 |
| tensorflow | 1 | 2.303 |
| kubernetes | 1 | 2.303 |
| *(all others)* | 1 | 2.303 |

### Sample TF-IDF Values (Sneha Patel — 6 skills, TF = 1/6 ≈ 0.1667)

| Skill | TF | IDF | TF-IDF |
|-------|----|-----|--------|
| python | 0.1667 | 0.511 | 0.0851 |
| tensorflow | 0.1667 | 2.303 | 0.3838 |
| keras | 0.1667 | 2.303 | 0.3838 |
| nlp | 0.1667 | 2.303 | 0.3838 |
| bert | 0.1667 | 2.303 | 0.3838 |
| data_visualization | 0.1667 | 1.204 | 0.2007 |

---

## Step 5 — JD Binary Vectors

**Goal:** Represent each job description as a binary vector over the shared vocabulary.

**Process:**
1. Normalize JD skills using the same `SKILL_ALIASES` map
2. For each term in vocabulary: `1` if the JD requires it, `0` otherwise
3. JDs do **NOT** use TF-IDF — binary only

**JD-1 (Kakao, ML Engineer) — active skills in vocab:**
```
bert, data_visualization, deep_learning, feature_engineering,
machine_learning, nlp, python, sql, statistics, tensorflow
```
> `pytorch` is in the JD but not in vocab (no resume has it) → ignored

**JD-2 (Naver, Backend Engineer) — active skills in vocab:**
```
ci_cd, docker, java, kubernetes, microservices, mysql, postgresql, rest_api, spring_boot
```
> `redis` is in the JD but not in vocab → ignored

**JD-3 (Line, Frontend Engineer) — active skills in vocab:**
```
aws, graphql, html_css, javascript, jest, nodejs, react, redux, rest_api, typescript, vue
```

---

## Step 6 — Cosine Similarity & Ranking

### Formula

```
Cosine(A, B) = (A · B) / (‖A‖ × ‖B‖)

where:
  A   = Resume TF-IDF vector
  B   = JD binary vector
  A·B = dot product (sum of element-wise products)
  ‖A‖ = Euclidean norm of A (sqrt of sum of squares)
```

### Why cosine similarity?

It measures the **angle** between two vectors, not their magnitude. This means a resume with fewer skills isn't penalized just for being shorter — it rewards skill overlap quality.

### All Scores

**JD-1 — Kakao (ML Engineer)**

| Rank | Candidate | Score | Matching Skills |
|------|-----------|-------|-----------------|
| 1 | Sneha Patel | **0.57** | python, tensorflow, nlp, bert, data_visualization |
| 2 | Karan Mehta | **0.53** | python, machine_learning, feature_engineering, sql, data_visualization |
| 3 | Arjun Sharma | **0.40** | python, machine_learning, sql, deep_learning |
| 4 | Meera Iyer | 0.35 | python, statistics, machine_learning, data_visualization |

**JD-2 — Naver (Backend Engineer)**

| Rank | Candidate | Score | Matching Skills |
|------|-----------|-------|-----------------|
| 1 | Rahul Gupta | **0.81** | java, spring_boot, mysql, microservices, docker, kubernetes |
| 2 | Ananya Krishnan | **0.28** | postgresql, ci_cd |
| 3 | Deepika Rao | **0.19** | java, rest_api |

**JD-3 — Line (Frontend Engineer)**

| Rank | Candidate | Score | Matching Skills |
|------|-----------|-------|-----------------|
| 1 | Aditya Kumar | **0.67** | react, typescript, graphql, redux, nodejs, jest |
| 2 | Priya Nair | **0.58** | javascript, react, nodejs, rest_api, html_css |
| 3 | Ananya Krishnan | **0.35** | javascript, vue, aws |

---

## Summary

The pipeline strictly follows the problem sheet spec:

```
Raw Resume Skills
      ↓
  Normalize (SKILL_ALIASES, lowercase, discard unknowns)
      ↓
  Deduplicate
      ↓
  Build Vocabulary (resume skills only, alphabetical)
      ↓
  TF-IDF Vectors for Resumes  ←→  Binary Vectors for JDs
      ↓
  Cosine Similarity (all resumes × all JDs)
      ↓
  Top 3 per JD (score desc, ties → alphabetical)
```
