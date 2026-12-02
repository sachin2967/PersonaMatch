# PersonaMatch

[![CI](https://github.com/sachin2967/PersonaMatch/actions/workflows/ci.yml/badge.svg)](https://github.com/sachin2967/PersonaMatch/actions/workflows/ci.yml)

A personality-aware recommendation demo. A user writes a short profile; the app ranks
~56,000 dating-profile records by a hybrid score that combines semantic similarity of
their free-text essays with lifestyle and age similarity, then re-ranks live from
like/dislike feedback. Built with Streamlit and Sentence-Transformers.

**Hosted demo:** https://personamatch.streamlit.app/

> **Demo only.** The records come from a public research dataset of real OkCupid profiles
> (see [Data and ethics](#data-and-ethics)). Do not use this to profile real people.

## How it works

```mermaid
flowchart LR
    U[User profile + essay] --> E[all-MiniLM-L6-v2<br/>essay embedding]
    E --> S1[Cosine similarity<br/>vs precomputed essay embeddings]
    U --> S2[Jaccard similarity<br/>on one-hot lifestyle features]
    U --> S3[Age proximity<br/>exp -0.1 x age gap]
    S1 --> F[Weighted score<br/>0.5 / 0.3 / 0.2]
    S2 --> F
    S3 --> F
    F --> R[Top 200 candidates]
    R --> L[Swipe feedback re-ranking<br/>+0.15 liked persona / -0.20 disliked]
```

| Component | Weight | Computed from |
| --- | ---: | --- |
| Personality | 50% | Cosine similarity of `all-MiniLM-L6-v2` embeddings of the essays |
| Lifestyle | 30% | Jaccard similarity over body type, diet, drinking, drugs, smoking, sign and religion seriousness |
| Demographics | 20% | `exp(-0.1 * |age difference|)` |

Candidates are first filtered for mutual compatibility: the user must be interested in the candidate's sex and the candidate in the user's (straight, gay and bisexual are handled). Each record also carries a coarse
"persona" label used by the feedback loop: a like adds 0.15 to every candidate with a liked
persona, a dislike subtracts 0.20.

The lifestyle selectors in the form are built from the categories that occur in the data, so
every choice maps onto a feature the candidates were encoded with. Body type and star-sign
seriousness are not asked; the user is assigned the most common value for both.

The weights are hand-chosen, not tuned, and there is no offline evaluation of match quality.

## Run it

Requires Python 3.10+ and [Git LFS](https://git-lfs.com) (the precomputed embeddings,
87 MB, are stored with LFS).

```bash
git lfs install
git clone https://github.com/sachin2967/PersonaMatch.git
cd PersonaMatch
python -m venv .venv && source .venv/bin/activate   # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py

# tests only (no torch / Streamlit needed)
pip install -r requirements-test.txt
pytest
```

The first run downloads the `all-MiniLM-L6-v2` model from Hugging Face.

The test suite (11 tests) covers the user/candidate encoding, the mutual orientation filter,
the score arithmetic, feedback re-ranking, and checks on the committed CSV (schema, no
free-text columns, every form choice encodable). The embedding-shape check skips itself if the
LFS file has not been pulled. CI runs the suite on every push and pull request.

## Repository layout

| Path | Contents |
| --- | --- |
| `app.py` | Streamlit UI |
| `matching.py` | Candidate filtering, scoring and feedback re-ranking (pure functions) |
| `tests/` | Unit tests for the matching logic and data checks |
| `requirements.txt` | Pinned runtime dependencies (used by the hosted demo) |
| `requirements-test.txt` | Minimal pinned dependencies for the tests and CI |
| `data/okcupid_cleaned.csv` | 56,780 cleaned profile records (demographic and lifestyle columns, persona label; no essay text) |
| `data/okcupid_essay_embeddings_v2.npy` | Precomputed essay embeddings (Git LFS) |
| `images/` | 855 decorative placeholder avatars (see below) |

## Data and ethics

- **Profiles:** derived from the OkCupid dataset published with Kim and Escobedo-Land,
  "OkCupid Data for Introductory Statistics and Data Science Courses", *Journal of Statistics
  Education* (2015) ([data repo](https://github.com/rudeboybert/JSE_OkCupid)): 59,946 public
  profiles of San Francisco-area users from June 2012, released with OkCupid's permission.
  The authors revised the data in 2021 to reduce re-identification risk (age noise, location
  fields removed, essays decoupled from profiles). This repo ships only cleaned categorical fields plus one essay embedding per row, not essay text,
  usernames or locations. Do not try to re-identify anyone.
- **Preprocessing is not reproducible from this repo.** The persona labels and the essay
  embeddings were produced offline from the full dataset, and the cleaned CSV was cut down from
  a 114 MB intermediate file; neither that pipeline nor the intermediate file is committed.
- **Avatars:** the images in `images/` are generic 400x400 face images in Roboflow's export
  format. They are assigned to results by row index purely for visual effect and do **not**
  depict the people in the dataset. The upstream image dataset and its license are not
  recorded here; see `images/ATTRIBUTION.md` before reusing them.
- The persona labels (e.g. "The Eclectic Creative") are heuristic groupings, not validated
  psychological categories.

## Limitations

- The compatibility score is unvalidated: no ground-truth matches, no A/B test.
- The data is a 2012-era snapshot of one dating site's users and is demographically skewed.
- Feedback re-ranking works at the persona level, so it is crude.
- State lives in the Streamlit session; nothing is stored between visits.

## License

MIT for the code. The dataset and the images keep their original terms.
