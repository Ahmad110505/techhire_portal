import os
import re
import json
import uuid
from typing import List, Dict, Tuple

import joblib
import numpy as np
from flask import Flask, render_template, request
from PyPDF2 import PdfReader

from sklearn.metrics.pairwise import cosine_similarity

import networkx as nx
import matplotlib.pyplot as plt

from sentence_transformers import SentenceTransformer
import google.generativeai as genai


# Flask app setup
app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "uploads"
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs("static", exist_ok=True)


TFIDF_PATH = "../models/tfidf_model.pkl"
KMEANS_MODEL_PATH = "../models/kmeans_model.pkl"
KMEANS_LABELS_PATH = "../models/kmeans_labels.pkl"



# Load trained models
import joblib

tfidf = joblib.load(TFIDF_PATH)
cluster_model = joblib.load(KMEANS_MODEL_PATH)

cluster_labels = joblib.load(KMEANS_LABELS_PATH)


# Embedding model for RAG
from sentence_transformers import SentenceTransformer
embed_model = SentenceTransformer("all-MiniLM-L6-v2")


# In-memory state
STATE = {
    "shortlisted": [],
    "chunks_db": {},   
    "embeds_db": {},   
}



# Text utils
def clean_text(text: str) -> str:
    text = text or ""
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^a-z0-9\+\#\.\-\/ ]+", " ", text)
    return text.strip()


def extract_pdf_pages(pdf_path: str) -> List[Dict]:
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages):
        raw = page.extract_text() or ""
        pages.append({"page": i + 1, "text": raw})
    return pages


def combine_pages(pages: List[Dict]) -> str:
    return "\n".join(p["text"] for p in pages)


def top_terms_from_tfidf(doc_text: str, top_k: int = 20) -> List[Tuple[str, float]]:
    vec = tfidf.transform([doc_text])
    if vec.nnz == 0:
        return []
    feature_names = tfidf.get_feature_names_out()
    coo = vec.tocoo()
    pairs = [(feature_names[i], float(v)) for i, v in zip(coo.col, coo.data)]
    pairs.sort(key=lambda x: x[1], reverse=True)
    return pairs[:top_k]


def find_evidence_snippets(pages: List[Dict], terms: List[str], max_snips: int = 8) -> List[Dict]:
    results = []
    for t in terms:
        t_low = t.lower()
        for p in pages:
            raw = p["text"] or ""
            raw_low = raw.lower()
            idx = raw_low.find(t_low)
            if idx != -1:
                start = max(0, idx - 80)
                end = min(len(raw), idx + 120)
                quote = raw[start:end].replace("\n", " ").strip()
                results.append({"page": p["page"], "term": t, "quote": quote})
                if len(results) >= max_snips:
                    return results
    return results


# Vacancy vector + cluster
def vacancy_to_vector(vac_title: str, vac_desc: str):
    vac_text = clean_text(f"{vac_title} {vac_desc}")
    vac_vec = tfidf.transform([vac_text])
    return vac_text, vac_vec


def predict_vacancy_cluster(vac_vec):
    cluster_id = int(cluster_model.predict(vac_vec)[0])
    label = cluster_labels.get(cluster_id, f"Cluster {cluster_id}")
    return cluster_id, label


def get_cluster_top_terms(cluster_id, top_k=15):
    feature_names = tfidf.get_feature_names_out()
    center = cluster_model.cluster_centers_[cluster_id]
    top_idx = center.argsort()[-top_k:][::-1]
    return [feature_names[i] for i in top_idx]




# Candidate scorin
def score_candidate(vac_vec, vac_terms: List[str], cv_text: str, cv_terms: List[str]):
    cv_vec = tfidf.transform([cv_text])
    sim = float(cosine_similarity(vac_vec, cv_vec)[0][0])

    vac_set = set(vac_terms)
    cv_set = set(cv_terms)
    matched = sorted(vac_set.intersection(cv_set))
    missing = sorted(vac_set.difference(cv_set))

    skill_score = len(matched) / max(1, len(vac_set))
    final = 0.7 * sim + 0.3 * skill_score

    return {
        "similarity": sim,
        "skill_score": float(skill_score),
        "final_score": float(final),
        "matched_skills": matched,
        "missing_skills": missing,
    }


# Graph mining
def build_candidate_graph(candidate_vectors: Dict[str, any], threshold: float = 0.25):
    ids = list(candidate_vectors.keys())
    G = nx.Graph()
    G.add_nodes_from(ids)

    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = ids[i], ids[j]
            sim = float(cosine_similarity(candidate_vectors[a], candidate_vectors[b])[0][0])
            if sim >= threshold:
                G.add_edge(a, b, weight=sim)

    pagerank = nx.pagerank(G, weight="weight") if G.number_of_edges() else {cid: 0.0 for cid in ids}
    deg = nx.degree_centrality(G) if G.number_of_nodes() else {}
    bet = nx.betweenness_centrality(G, weight="weight") if G.number_of_nodes() else {}
    clo = nx.closeness_centrality(G) if G.number_of_nodes() else {}

    duplicates = [(u, v, float(d["weight"])) for u, v, d in G.edges(data=True) if d.get("weight", 0) >= 0.90]
    outliers = [n for n in G.nodes() if G.degree(n) == 0]

    metrics = []
    for cid in ids:
        metrics.append({
            "candidate_id": cid,
            "pagerank": float(pagerank.get(cid, 0.0)),
            "degree_centrality": float(deg.get(cid, 0.0)),
            "betweenness_centrality": float(bet.get(cid, 0.0)),
            "closeness_centrality": float(clo.get(cid, 0.0)),
        })

    return G, metrics, duplicates, outliers


def save_graph_plot(G, out_path="static/graph.png"):
    plt.figure(figsize=(10, 7))
    pos = nx.spring_layout(G, seed=42)

    widths = [2 + 6 * G[u][v]["weight"] for u, v in G.edges()]
    nx.draw_networkx_nodes(G, pos, node_size=900)
    nx.draw_networkx_labels(G, pos, font_size=10)
    nx.draw_networkx_edges(G, pos, width=widths, alpha=0.6)

    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    return out_path


# RAG: chunk w embed w retrieve

def chunk_text_words(text: str, chunk_size: int = 450, overlap: int = 80, min_words: int = 20) -> List[str]:
    words = text.split()
    if not words:
        return []

    chunks = []
    step = max(1, chunk_size - overlap)

    for start in range(0, len(words), step):
        chunk = words[start:start + chunk_size]

        if len(chunk) < min_words:
            if start == 0:
                chunks.append(" ".join(chunk))
            break

        chunks.append(" ".join(chunk))

    return chunks



def build_candidate_chunks(shortlisted_pages: Dict[str, List[Dict]]):
    chunks_db = {}
    embeds_db = {}

    for cid, pages in shortlisted_pages.items():
        all_chunks = []
        for p in pages:
            cleaned = clean_text(p["text"])
            for ch in chunk_text_words(cleaned, chunk_size=450, overlap=80):
                all_chunks.append({"chunk": ch, "page": p["page"]})

        chunks_db[cid] = all_chunks
        if all_chunks:
            emb = embed_model.encode([c["chunk"] for c in all_chunks], normalize_embeddings=True)
            embeds_db[cid] = np.array(emb)
        else:
            embeds_db[cid] = np.zeros((0, 384))

    return chunks_db, embeds_db


def retrieve_chunks(query: str, cid: str, chunks_db, embeds_db, top_k: int = 12):
    if cid not in chunks_db or embeds_db[cid].shape[0] == 0:
        return []

    query_emb = embed_model.encode([clean_text(query)], normalize_embeddings=True)
    sims = cosine_similarity(query_emb, embeds_db[cid])[0]

    k = min(top_k, len(sims))
    idxs = sims.argsort()[-k:][::-1]

    results = []
    for i in idxs:
        i = int(i)
        results.append({
            "candidate_id": cid,
            "page": chunks_db[cid][i]["page"],
            "chunk": chunks_db[cid][i]["chunk"],
            "score": float(sims[i]),
        })
    return results

# al 7l ta3 Gemini 
def init_gemini():
    genai.configure(api_key="AIzaSyCLuXaUoGiaBCV-1t_su4ke1E6kBConZJg")
    return genai.GenerativeModel("gemini-2.5-flash")



def gemini_answer_from_evidence(model, recruiter_q: str, evidence_list: List[Dict]):
    if not evidence_list:
        return {
            "answer": "Not found in CV.",
            "note": "No supporting evidence retrieved.",
            "evidence_sent": ""
        }

    evidence_lines = []
    for e in evidence_list:
        short_quote = e["chunk"][:160].replace("\n", " ").strip()
        evidence_lines.append(f"({e['candidate_id']}, Page {e['page']}, \"{short_quote}\")")

    prompt = f"""
You are an evidence-based CV assistant.
Answer ONLY using the citations below.
If the answer is not supported, respond exactly: Not found in CV.

Mandatory citation format for every claim:
(CandidateID, Page, short quote)

Recruiter question:
{recruiter_q}

Citations you may use (only these):
{chr(10).join(evidence_lines)}
"""
    resp = model.generate_content(prompt)
    text = resp.text.strip() if hasattr(resp, "text") else str(resp)

    return {
        "answer": text,
        "note": "",
        "evidence_sent": "\n".join(evidence_lines)
    }


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/process")
def process():
    vac_title = request.form.get("vacancy_title", "")
    vac_desc = request.form.get("vacancy_desc", "")
    files = request.files.getlist("cvs")[:10]

    vacancy_text, vac_vec = vacancy_to_vector(vac_title, vac_desc)
    cluster_id, cluster_label = predict_vacancy_cluster(vac_vec)
    cluster_terms = get_cluster_top_terms(cluster_id)

    vac_top_terms = [t for t, _ in top_terms_from_tfidf(vacancy_text, top_k=20)]

    candidates = []
    candidate_pages = {}
    candidate_vectors = {}

    for idx, f in enumerate(files, start=1):
        cid = f"C{idx:02d}"

        filename = f"{uuid.uuid4().hex}_{f.filename}"
        path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        f.save(path)

        pages = extract_pdf_pages(path)
        full_clean = clean_text(combine_pages(pages))

        cv_top_terms = [t for t, _ in top_terms_from_tfidf(full_clean, top_k=20)]
        evidence = find_evidence_snippets(pages, cv_top_terms[:10], max_snips=8)

        scores = score_candidate(vac_vec, vac_top_terms, full_clean, cv_top_terms)

        candidates.append({
            "candidate_id": cid,
            "cv_top_terms": cv_top_terms,
            "evidence_snippets": evidence,
            **scores
        })

        candidate_pages[cid] = pages
        candidate_vectors[cid] = tfidf.transform([full_clean])

    candidates.sort(key=lambda x: x["final_score"], reverse=True)

    top_n = min(5, len(candidates))
    shortlisted = [c["candidate_id"] for c in candidates[:top_n]]

    # Graph mining
    G, metrics, duplicates, outliers = build_candidate_graph(candidate_vectors, threshold=0.25)
    save_graph_plot(G, "static/graph.png")

    # RAG activation: only after shortlisting
    short_pages = {cid: candidate_pages[cid] for cid in shortlisted}
    chunks_db, embeds_db = build_candidate_chunks(short_pages)

    STATE["shortlisted"] = shortlisted
    STATE["chunks_db"] = chunks_db
    STATE["embeds_db"] = embeds_db

    return render_template(
        "results.html",
        cluster_id=cluster_id,
        cluster_label=cluster_label,
        cluster_terms=cluster_terms,
        candidates=candidates,
        shortlisted=shortlisted,
        metrics=metrics,
        duplicates=duplicates,
        outliers=outliers,
        top_n=top_n
    )

@app.post("/chat")
def chat():
    if not STATE["shortlisted"]:
        return render_template("chat.html", error="Chatbot is disabled until shortlisting is complete.")

    cid = request.form.get("candidate_id", "").strip()
    query = request.form.get("query", "").strip()

    if cid not in STATE["shortlisted"]:
        return render_template("chat.html", error="You can only chat about shortlisted candidates.")

    if not query:
        return render_template("chat.html", error="Please enter a recruiter question.")

    model = init_gemini()  

    evidence = retrieve_chunks(
        query=query,
        cid=cid,
        chunks_db=STATE["chunks_db"],
        embeds_db=STATE["embeds_db"],
        top_k=12
    )

    ans = gemini_answer_from_evidence(model, query, evidence)
    return render_template("chat.html", answer=ans, query=query, candidate_id=cid)


if __name__ == "__main__":
    app.run(debug=True)
