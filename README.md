# Resume Matching Engine — Redrob AI Campus Hackathon

> **Competition:** Redrob AI Campus Hackathon — Individual  
> **Problem:** Build a Resume Matching Engine  
> **Language:** Python (standard library only)  
> **AI Tool Used:** Redrob AI  

---

## Problem Statement

Given **10 resumes** from Indian university students and **3 Job Descriptions (JDs)** from Korean tech companies, build a program that:

- Normalizes noisy resume skill data
- Computes TF-IDF vectors for resumes
- Builds binary vectors for job descriptions
- Calculates cosine similarity between resumes and JDs
- Outputs the **Top 3 matching candidates per JD**

---

## Final Results

| JD | Company | Role | Top 3 Candidates |
|----|---------|------|-----------------|
| JD-1 | Kakao (Seoul) | ML Engineer | Sneha Patel(0.57), Karan Mehta(0.53), Arjun Sharma(0.40) |
| JD-2 | Naver (Seongnam) | Backend Engineer | Rahul Gupta(0.81), Ananya Krishnan(0.28), Deepika Rao(0.19) |
| JD-3 | Line (Seoul) | Frontend Engineer | Aditya Kumar(0.67), Priya Nair(0.58), Ananya Krishnan(0.35) |

---

## Project Structure

```
resume-matching-engine/
│
├── resume_matching_final.py   # Main solution file
├── README.md                  # This file
└── WALKTHROUGH.md             # Step-by-step explanation
```

---

## How to Run

No external libraries required. Pure Python 3.

```bash
python3 resume_matching_final.py
```

### Expected Output

```
STEP 1+2: Normalized & Deduplicated Resume Skills
STEP 3: Shared Vocabulary (48 terms)
STEP 4: TF-IDF Vectors
STEP 5: JD Binary Vectors
STEP 6: FINAL RANKINGS — Top 3 Candidates per JD

JD-1 — Kakao (ML Engineer)
Sneha Patel(0.57), Karan Mehta(0.53), Arjun Sharma(0.40)

JD-2 — Naver (Backend Engineer)
Rahul Gupta(0.81), Ananya Krishnan(0.28), Deepika Rao(0.19)

JD-3 — Line (Frontend Engineer)
Aditya Kumar(0.67), Priya Nair(0.58), Ananya Krishnan(0.35)
```

---

## Rules Followed

| Rule | Implementation |
|------|---------------|
| No external libraries | Only `math` from standard library |
| SKILL_ALIASES not modified | Used exactly as provided in problem sheet |
| Vocabulary from resumes only | JD skills are NOT added to vocab |
| TF formula | `TF = 1/N` where N = unique skills per resume |
| IDF formula | `IDF = ln(10 / df)` — natural log, no smoothing |
| JD vectors | Binary (1/0), not TF-IDF |
| Cosine similarity | `dot(A,B) / (‖A‖ × ‖B‖)` |
| Tie-breaking | Alphabetical by candidate name |
