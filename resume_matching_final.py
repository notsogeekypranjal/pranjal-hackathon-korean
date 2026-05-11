import math

# ============================================================
# SKILL_ALIASES — Use Exactly As Provided. DO NOT MODIFY.
# ============================================================
SKILL_ALIASES = {
    # Languages
    "python": "python",
    "pyhton": "python",
    "java": "java",
    "javascript": "javascript",
    "javascrpit": "javascript",
    "js": "javascript",
    "typescript": "typescript",
    "typescrpit": "typescript",
    "c++": "cpp",
    "cpp": "cpp",
    "r": "r",
    "kotlin": "kotlin",
    # ML / Data
    "machinelearning": "machine_learning",
    "machine learning": "machine_learning",
    "ml": "machine_learning",
    "sklearn": "machine_learning",
    "deeplearning": "deep_learning",
    "deep learning": "deep_learning",
    "deep-learning": "deep_learning",
    "tensorflow": "tensorflow",
    "pytorch": "pytorch",
    "keras": "keras",
    "nlp": "nlp",
    "bert": "bert",
    "xgboost": "xgboost",
    "feature engineering": "feature_engineering",
    "statistics": "statistics",
    "stats": "statistics",
    "regression": "regression",
    "clustering": "clustering",
    "data-viz": "data_visualization",
    "data visualization": "data_visualization",
    "data viz": "data_visualization",
    "matplotlib": "data_visualization",
    "tableau": "data_visualization",
    "power-bi": "data_visualization",
    "power bi": "data_visualization",
    "powerbi": "data_visualization",
    "pandas": "pandas",
    "numpy": "numpy",
    # Web — Frontend
    "react": "react",
    "reacts": "react",
    "reactjs": "react",
    "vue": "vue",
    "vue.js": "vue",
    "vuejs": "vue",
    "redux": "redux",
    "tailwind": "tailwind",
    "html/css": "html_css",
    "html css": "html_css",
    "html": "html_css",
    "css": "html_css",
    "jest": "jest",
    "graphql": "graphql",
    # Web — Backend
    "node.js": "nodejs",
    "nodejs": "nodejs",
    "node js": "nodejs",
    "flask": "flask",
    "spring boot": "spring_boot",
    "springboot": "spring_boot",
    "rest api": "rest_api",
    "rest": "rest_api",
    "restapi": "rest_api",
    "microservices": "microservices",
    # Databases
    "sql": "sql",
    "mysql": "mysql",
    "mysq": "mysql",
    "postgresql": "postgresql",
    "postgres": "postgresql",
    "mongodb": "mongodb",
    "redis": "redis",
    # DevOps / Cloud
    "docker": "docker",
    "kubernetes": "kubernetes",
    "kubernates": "kubernetes",
    "k8s": "kubernetes",
    "ci/cd": "ci_cd",
    "cicd": "ci_cd",
    "ci cd": "ci_cd",
    "aws": "aws",
    # Mobile
    "android": "android",
    "firebase": "firebase",
    # CS Fundamentals
    "algorithms": "algorithms",
    "algoritms": "algorithms",
    "data structure": "data_structures",
    "data structures": "data_structures",
    "competitive programming": "competitive_programming",
    # Design
    "ui/ux": "ui_ux",
    "ui ux": "ui_ux",
    "figma": "figma",
}

# ============================================================
# RESUME DATASET — 10 Candidates (raw, noisy skills)
# ============================================================
RESUMES = [
    ("Arjun Sharma",    "Pyhton, MachineLearning, SQL, pandas, numpy, Deep-learning"),
    ("Priya Nair",      "JavaScrpit, Reacts, Node.JS, MongoDb, REST api, HTML/CSS"),
    ("Rahul Gupta",     "Java, Spring Boot, MySql, Microservices, Docker, kubernates"),
    ("Sneha Patel",     "Python, TensorFlow, Keras, NLP, BERT, data-viz, matplotlib"),
    ("Vikram Singh",    "C++, Algoritms, Data Structure, competitive programming, python"),
    ("Ananya Krishnan", "javascript, vue.js, python, flask, PostgreSQL, AWS, CI/CD"),
    ("Karan Mehta",     "Python, Sklearn, XGboost, feature engineering, SQL, tableau"),
    ("Deepika Rao",     "Java, Android, Kotlin, Firebase, REST, UI/UX, figma"),
    ("Aditya Kumar",    "Reactjs, TypeScrpit, GraphQL, redux, tailwind, nodejs, jest"),
    ("Meera Iyer",      "python, R, statistics, ML, regression, clustering, Power-BI"),
]

# ============================================================
# JOB DESCRIPTION DATASET — 3 JDs
# (Required + Preferred skills combined, as per problem sheet)
# ============================================================
JDS = [
    ("JD-1 — Kakao (ML Engineer)",
     "Python, Machine Learning, Deep Learning, TensorFlow, PyTorch, SQL, Data Visualization, NLP, BERT, Feature Engineering, Statistics"),
    ("JD-2 — Naver (Backend Engineer)",
     "Java, Spring Boot, MySQL, PostgreSQL, Microservices, Docker, Kubernetes, REST API, CI/CD, Redis"),
    ("JD-3 — Line (Frontend Engineer)",
     "JavaScript, React, Vue, TypeScript, REST API, HTML/CSS, Node.js, GraphQL, Redux, Jest, AWS"),
]


# ============================================================
# STEP 1 + 2: Skill Normalization & Deduplication
# ============================================================
def normalize_skills(raw_skills: str) -> list:
    """
    - Split on commas
    - Lowercase each token
    - Map token to canonical form via SKILL_ALIASES
    - Discard tokens not in alias map
    - Remove duplicates (preserve first occurrence order)
    """
    tokens = [t.strip().lower() for t in raw_skills.split(",")]
    seen = set()
    canonical = []
    for tok in tokens:
        if tok in SKILL_ALIASES:
            c = SKILL_ALIASES[tok]
            if c not in seen:
                seen.add(c)
                canonical.append(c)
        # tokens not in SKILL_ALIASES are discarded
    return canonical


# ============================================================
# STEP 3: Build Vocabulary (from resume skills ONLY)
# ============================================================
def build_vocabulary(normalized_resumes: list) -> list:
    """
    Collect all unique canonical skills from resumes.
    Sort alphabetically — same order used for all vectors.
    """
    vocab_set = set()
    for _, skills in normalized_resumes:
        vocab_set.update(skills)
    return sorted(vocab_set)


# ============================================================
# STEP 4: Compute TF-IDF Vectors (resumes only)
# ============================================================
def compute_tfidf_vectors(normalized_resumes: list, vocab: list) -> list:
    """
    TF(skill, resume) = 1 / N
        where N = total unique skills in the resume (after dedup)

    IDF(skill) = ln(10 / df(skill))
        where df = number of resumes containing the skill
        Total corpus = 10 resumes, natural log, NO smoothing

    TF-IDF = TF * IDF
    Returns list of (name, vector) where vector has length = len(vocab)
    """
    N_DOCS = 10

    # Compute df for each skill (how many resumes contain it)
    df = {skill: 0 for skill in vocab}
    for _, skills in normalized_resumes:
        for skill in set(skills):  # set() ensures each resume counted once per skill
            if skill in df:
                df[skill] += 1

    # Compute IDF for each skill in vocab
    idf = {skill: math.log(N_DOCS / df[skill]) for skill in vocab}

    # Build TF-IDF vector per resume
    tfidf_vectors = []
    for name, skills in normalized_resumes:
        n = len(skills)          # N = unique skill count (already deduped)
        tf = 1 / n               # TF = 1/N for every skill (after dedup, count is always 1)
        vec = []
        for skill in vocab:
            if skill in skills:
                vec.append(tf * idf[skill])
            else:
                vec.append(0.0)
        tfidf_vectors.append((name, vec))

    return tfidf_vectors, idf


# ============================================================
# STEP 5: Build JD Binary Vectors
# ============================================================
def build_jd_binary_vector(raw_skills: str, vocab: list) -> list:
    """
    Normalize JD skills using the same alias map.
    Build a BINARY vector over the shared vocabulary:
        1 if skill is in JD, 0 otherwise.
    NOTE: JDs use binary vectors, NOT TF-IDF.
    """
    normalized = normalize_skills(raw_skills)
    jd_skill_set = set(normalized)
    return [1 if skill in jd_skill_set else 0 for skill in vocab]


# ============================================================
# STEP 6: Cosine Similarity & Ranking
# ============================================================
def cosine_similarity(a: list, b: list) -> float:
    """
    Cosine(A, B) = dot(A, B) / (|A| * |B|)
    A = Resume TF-IDF vector
    B = JD binary vector
    |A| = Euclidean norm of A
    """
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x ** 2 for x in a))
    norm_b = math.sqrt(sum(x ** 2 for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def rank_candidates(tfidf_vectors: list, jd_vector: list) -> list:
    """
    Compute cosine similarity for all resumes against one JD.
    Sort by score descending, break ties alphabetically by name.
    Return top 3.
    """
    scores = []
    for name, vec in tfidf_vectors:
        score = cosine_similarity(vec, jd_vector)
        scores.append((name, score))
    scores.sort(key=lambda x: (-x[1], x[0]))
    return scores[:3]


# ============================================================
# MAIN PIPELINE
# ============================================================

# Step 1+2: Normalize and deduplicate resume skills
normalized_resumes = [(name, normalize_skills(raw)) for name, raw in RESUMES]

print("=" * 60)
print("STEP 1+2: Normalized & Deduplicated Resume Skills")
print("=" * 60)
for name, skills in normalized_resumes:
    print(f"{name:20s}: {skills}")

# Step 3: Build vocabulary from resume skills only
vocab = build_vocabulary(normalized_resumes)

print(f"\n{'=' * 60}")
print(f"STEP 3: Shared Vocabulary ({len(vocab)} terms, alphabetically sorted)")
print("=" * 60)
print(vocab)

# Step 4: Compute TF-IDF vectors for resumes
tfidf_vectors, idf = compute_tfidf_vectors(normalized_resumes, vocab)

print(f"\n{'=' * 60}")
print("STEP 4: TF-IDF Vectors (non-zero entries only)")
print("=" * 60)
for name, vec in tfidf_vectors:
    non_zero = {vocab[i]: round(vec[i], 4) for i in range(len(vocab)) if vec[i] > 0}
    print(f"{name:20s}: {non_zero}")

# Step 5: Build binary JD vectors
normalized_jds = [(label, normalize_skills(raw)) for label, raw in JDS]
jd_binary_vectors = [(label, build_jd_binary_vector(raw, vocab)) for label, raw in JDS]

print(f"\n{'=' * 60}")
print("STEP 5: Normalized JD Skills & Binary Vectors (non-zero)")
print("=" * 60)
for (label, skills), (_, bvec) in zip(normalized_jds, jd_binary_vectors):
    active = [vocab[i] for i in range(len(vocab)) if bvec[i] == 1]
    print(f"{label}")
    print(f"  Normalized skills : {skills}")
    print(f"  In vocab (binary=1): {active}")
    print()

# Step 6: Rank and output results
print("=" * 60)
print("STEP 6: FINAL RANKINGS — Top 3 Candidates per JD")
print("=" * 60)
for (jd_label, _), (_, jd_vec) in zip(JDS, jd_binary_vectors):
    top3 = rank_candidates(tfidf_vectors, jd_vec)
    result_str = ", ".join(f"{name}({score:.2f})" for name, score in top3)
    print(f"\n{jd_label}")
    print(result_str)
