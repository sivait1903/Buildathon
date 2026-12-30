import truststore; truststore.inject_into_ssl()
from dotenv import load_dotenv; load_dotenv(override=True)

import re, os
import chromadb
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer

OFFICERS = [
    "Assistant Agricultural Officer", "Assistant Seed Officer", "Deputy Agricultural Officer",
    "Agricultural Officer", "Assistant Director of Agriculture", "Joint Director of Agriculture",
    "Assistant Executive Engineer", "Executive Engineer", "Superintending Engineer",
    "Chief Engineer", "District Agriculture Officer",
]
AMOUNT = re.compile(r"(Rs\.?\s?[\d,]+/?-?[^.;]{0,60}|\d+\s?%[^.;]{0,60})", re.I)
ELIG = re.compile(r"(all farmers[^.]*|preference[^.]*|eligible[^.]*|SC/ST[^.]*|"
                  r"small/marginal[^.]*|women[^.]*|limited to[^.]*)", re.I)
STOP = {"the", "of", "for", "to", "in", "and", "scheme", "what", "is", "a", "how",
        "much", "who", "do", "i", "are", "can", "me", "about", "tell"}


# ---------- Data loading ----------
def load_chunks(path="schemes.md"):
    chunks, section, scheme, buf = [], "", "", []

    def flush():
        if buf and scheme:
            chunks.append({"id": len(chunks), "scheme": scheme, "section": section,
                           "text": "\n".join(buf).strip()})

    for line in open(path, encoding="utf-8"):
        line = line.rstrip()
        if line.startswith("## "):
            flush(); buf.clear(); section = line[3:]; scheme = ""
        elif line.startswith("### "):
            flush(); buf.clear(); scheme = re.sub(r"^\d+\.\s*", "", line[4:])
        elif line.strip():
            buf.append(line)
    flush()

    final = []
    for c in chunks:
        t = c["text"]
        for i in range(0, len(t), 1200):
            final.append({**c, "id": len(final), "text": t[i:i + 1200]})
    return final


# ---------- Vector store (ChromaDB) ----------
class VectorStore:
    def __init__(self, chunks, path="chroma_db", rebuild=False):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.client = chromadb.PersistentClient(path=path)
        if rebuild:
            try:
                self.client.delete_collection("schemes")
            except Exception:
                pass
        self.col = self.client.get_or_create_collection(
            "schemes", metadata={"hnsw:space": "cosine"})
        if self.col.count() == 0 and chunks:
            docs = [f'{c["scheme"]}. {c["text"]}' for c in chunks]
            self.col.add(
                ids=[str(c["id"]) for c in chunks],
                documents=docs,
                embeddings=self.model.encode(docs).tolist(),
                metadatas=[{"scheme": c["scheme"], "section": c["section"],
                            "text": c["text"]} for c in chunks],
            )

    def search(self, q, k=4):
        res = self.col.query(query_embeddings=self.model.encode([q]).tolist(),
                             n_results=k)
        out = []
        for cid, meta, dist in zip(res["ids"][0], res["metadatas"][0], res["distances"][0]):
            out.append(({"id": cid, "scheme": meta["scheme"], "section": meta["section"],
                         "text": meta["text"]}, 1 - dist))
        return out

    def count(self):
        return self.col.count()


# ---------- Knowledge graph (Neo4j Aura) ----------
class KnowledgeGraph:
    def __init__(self, chunks=None, rebuild=False):
        uri = os.getenv("NEO4J_URI")
        user = os.getenv("NEO4J_USER") or os.getenv("NEO4J_USERNAME")
        pwd = os.getenv("NEO4J_PASSWORD")
        self.db = os.getenv("NEO4J_DATABASE", "neo4j")
        if not (uri and user and pwd):
            raise RuntimeError("Set NEO4J_URI, NEO4J_USER and NEO4J_PASSWORD in .env")
        self.driver = GraphDatabase.driver(uri, auth=(user, pwd))
        self.driver.verify_connectivity()

        with self._session() as s:
            for label in ("Scheme", "Subsidy", "Eligibility", "Officer", "Category"):
                s.run(f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:{label}) "
                      f"REQUIRE n.name IS UNIQUE")
            if rebuild:
                s.run("MATCH (n) DETACH DELETE n")
            empty = s.run("MATCH (n:Scheme) RETURN count(n) AS c").single()["c"] == 0
        if empty and chunks:
            self._build(chunks)

    def _session(self):
        return self.driver.session(database=self.db)

    def _build(self, chunks):
        with self._session() as s:
            for c in chunks:
                sch, t = c["scheme"], c["text"]
                s.run("MERGE (:Scheme {name:$n})", n=sch)
                if c["section"]:
                    s.run("MATCH (s:Scheme {name:$s}) MERGE (c:Category {name:$c}) "
                          "MERGE (s)-[:BELONGS_TO]->(c)", s=sch, c=c["section"])
                for m in set(x.strip()[:80] for x in AMOUNT.findall(t)):
                    s.run("MATCH (s:Scheme {name:$s}) MERGE (n:Subsidy {name:$m}) "
                          "MERGE (s)-[:OFFERS]->(n)", s=sch, m=m)
                for m in set(x.strip()[:100] for x in ELIG.findall(t)):
                    s.run("MATCH (s:Scheme {name:$s}) MERGE (n:Eligibility {name:$m}) "
                          "MERGE (s)-[:ELIGIBILITY]->(n)", s=sch, m=m)
                for o in OFFICERS:
                    if o.lower() in t.lower():
                        s.run("MATCH (s:Scheme {name:$s}) MERGE (n:Officer {name:$o}) "
                              "MERGE (s)-[:CONTACT]->(n)", s=sch, o=o)

    def match_schemes(self, q):
        words = [w for w in re.findall(r"\w+", q.lower())
                 if w not in STOP and len(w) > 2]
        if not words:
            return []
        with self._session() as s:
            r = s.run("""MATCH (s:Scheme)
                         WITH s, [w IN $words WHERE toLower(s.name) CONTAINS w] AS hit
                         WHERE size(hit) > 0
                         RETURN s.name AS name ORDER BY size(hit) DESC LIMIT 3""",
                      words=words)
            return [x["name"] for x in r]

    def officer_in_query(self, q):
        return [o for o in OFFICERS if o.lower() in q.lower()]

    def facts(self, schemes, officers=()):
        out = []
        with self._session() as s:
            if schemes:
                r = s.run("MATCH (s:Scheme)-[r]->(n) WHERE s.name IN $names "
                          "RETURN s.name AS a, type(r) AS rel, n.name AS b",
                          names=list(schemes))
                out += [(x["a"], x["rel"], x["b"]) for x in r]
            if officers:
                r = s.run("MATCH (s:Scheme)-[r:CONTACT]->(o:Officer) WHERE o.name IN $o "
                          "RETURN s.name AS a, type(r) AS rel, o.name AS b",
                          o=list(officers))
                out += [(x["a"], x["rel"], x["b"]) for x in r]
        return out

    def stats(self):
        with self._session() as s:
            n = s.run("MATCH (n) RETURN count(n) AS c").single()["c"]
            e = s.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
        return n, e


# ---------- Hybrid pipeline ----------
class HybridRAG:
    def __init__(self, md="schemes.md", rebuild=False):
        self.chunks = load_chunks(md)
        self.vs = VectorStore(self.chunks, rebuild=rebuild)
        self.kg = KnowledgeGraph(self.chunks, rebuild=rebuild)

    def retrieve(self, q, use_vector=True, use_kg=True, k=4):
        vec_hits, facts, schemes = [], [], []
        if use_vector:
            vec_hits = self.vs.search(q, k)
        if use_kg:
            schemes = self.kg.match_schemes(q)
            if use_vector:
                for c, _ in vec_hits[:2]:
                    if c["scheme"] not in schemes:
                        schemes.append(c["scheme"])
            facts = self.kg.facts(schemes, self.kg.officer_in_query(q))
        return {"vector": vec_hits, "facts": facts, "schemes": schemes}

    def build_context(self, r):
        parts = []
        if r["vector"]:
            parts.append("## Document passages")
            for c, s in r["vector"]:
                parts.append(f'[{c["scheme"]}] {c["text"]}')
        if r["facts"]:
            parts.append("## Knowledge graph facts")
            parts += [f"{a} --{b}--> {c}" for a, b, c in r["facts"]]
        return "\n".join(parts)


# ---------- LLM answer ----------
def generate(question, context, model="gpt-4.1-mini"):
    if not os.getenv("OPENAI_API_KEY"):
        return "(No OPENAI_API_KEY set. Showing retrieved context only.)\n\n" + context[:1500]
    from openai import OpenAI
    msg = [
        {"role": "system", "content": "You answer questions on Tamil Nadu paddy schemes "
         "using ONLY the context. Cite scheme names. Give amounts, eligibility and "
         "officers when present. If the answer is not in the context, say so."},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]
    return OpenAI().chat.completions.create(
        model=model, messages=msg, temperature=0).choices[0].message.content