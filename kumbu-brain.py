"""
Kumbu Brain — Vector Memory Service

Receives store/retrieve/retract requests from seva-brain.
Embeds text using nomic-embed-text via local Ollama.
Stores and searches vectors using LanceDB (embedded, no separate server).

Endpoints:
  POST   /store     — embed and store a fact
  POST   /retrieve  — embed query and return similar facts
  DELETE /retract   — delete a fact by content match
  GET    /health    — health check
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import httpx
import lancedb
import pyarrow as pa
import uuid
import logging
from pathlib import Path
import numpy as np

# --- Configuration ---
OLLAMA_URL        = "http://localhost:11434"
EMBED_MODEL       = "nomic-embed-text"
VECTOR_SIZE       = 768      # nomic-embed-text output dimension
DB_PATH           = Path.home() / "kumbu-brain" / "lancedb"
TABLE_NAME        = "seva_facts"
TOP_K             = 5
SCORE_THRESHOLD   = 0.5     # maximum distance to return (0-1, lower = stricter)
RETRACT_THRESHOLD = 0.15     # maximum distance to allow deletion

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("kumbu-brain")

app = FastAPI(title="kumbu-brain")

# --- LanceDB setup ---
DB_PATH.mkdir(parents=True, exist_ok=True)
db = lancedb.connect(str(DB_PATH))

# Schema: id (string), vector (768 floats), statement (string)
SCHEMA = pa.schema([
    pa.field("id",        pa.utf8()),
    pa.field("vector",    pa.list_(pa.float32(), VECTOR_SIZE)),
    pa.field("statement", pa.utf8()),
])


def get_table():
    """Get the facts table, creating it if it doesn't exist."""
    if TABLE_NAME in db.table_names():
        return db.open_table(TABLE_NAME)
    return db.create_table(TABLE_NAME, schema=SCHEMA)


# --- Embedding helper ---
async def embed(text: str) -> list[float]:
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(
            f"{OLLAMA_URL}/api/embeddings",
            json={"model": EMBED_MODEL, "prompt": text},
        )
        response.raise_for_status()
        return response.json()["embedding"]


# --- Request models ---
class StoreRequest(BaseModel):
    statement: str

class RetrieveRequest(BaseModel):
    query: str

class RetractRequest(BaseModel):
    statement: str

class SearchRequest(BaseModel):
    query: str
    limit: int = 10


# --- Endpoints ---
@app.post("/store")
async def store(req: StoreRequest):
    vector = await embed(req.statement)
    point_id = str(uuid.uuid4())
    table = get_table()

    table.add([{
        "id":        point_id,
        "vector":    vector,
        "statement": req.statement,
    }])

    log.info(f"Stored: {req.statement}")
    return {"status": "stored", "id": point_id, "statement": req.statement}


@app.post("/retrieve")
async def retrieve(req: RetrieveRequest):
    vector = await embed(req.query)
    table = get_table()

    results = (
        table.search(vector)
             .limit(TOP_K)
             .to_list()
    )

    # LanceDB returns _distance (lower = closer for cosine).
    # Convert to similarity: score = 1 - distance
    filtered = [
        {"statement": r["statement"], "score": round(r["_distance"], 4)}
        for r in results
        if r["_distance"] >= SCORE_THRESHOLD
    ]

    if not filtered:
        return {"results": [], "message": "No relevant facts found."}

    log.info(f"Retrieved {len(filtered)} facts for query: {req.query}")
    return {"results": filtered}


@app.delete("/retract")
async def retract(req: RetractRequest):
    vector = await embed(req.statement)
    table = get_table()

    results = (
        table.search(vector)
             .limit(1)
             .to_list()
    )

    if not results:
        raise HTTPException(
            status_code=404,
            detail=f"No matching fact found for: {req.statement}"
        )

    top = results[0]
    similarity = top["_distance"]

    if similarity > RETRACT_THRESHOLD:
        raise HTTPException(
            status_code=404,
            detail=f"Closest match scored {similarity:.2f} — too low to safely delete. Provide a closer match to the original statement."
        )

    table.delete(f"id = '{top['id']}'")

    log.info(f"Retracted: {top['statement']}")
    return {"status": "retracted", "statement": top["statement"]}


@app.get("/health")
def health():
    table = get_table()
    return {"status": "ok", "table": TABLE_NAME, "count": table.count_rows()}


@app.get("/facts")
def facts(limit: int = 50):
    table = get_table()
    dataset = table.to_lance().to_table(columns=["id", "statement"])
    if limit < dataset.num_rows:
        dataset = dataset.slice(0, limit)
    rows = dataset.to_pydict()
    return {
        "facts": [
            {"id": i, "statement": s}
            for i, s in zip(rows["id"], rows["statement"])
        ]
    }


@app.post("/search")
async def search(req: SearchRequest):
    vector = await embed(req.query)
    table = get_table()
    results = table.search(vector).limit(req.limit).to_list()
    items = [
        {
            "id": r["id"],
            "statement": r["statement"],
            "score": round(1 / (1 + r["_distance"]), 4),
        }
        for r in results
    ]
    return {"results": items}


@app.get("/facts/projected")
def facts_projected():
    table = get_table()
    dataset = table.to_lance().to_table(columns=["id", "vector", "statement"])
    data = dataset.to_pydict()

    if not data["id"]:
        return {"points": []}

    vectors = np.array(data["vector"], dtype=np.float32)  # (n, 768)

    if len(vectors) < 2:
        coords = np.zeros((len(vectors), 2))
    else:
        mean = vectors.mean(axis=0)
        centered = vectors - mean
        _, _, Vt = np.linalg.svd(centered, full_matrices=False)
        coords = centered @ Vt[:2].T  # (n, 2)

    # Normalize each axis to [-1, 1]
    for i in range(2):
        col = coords[:, i]
        max_abs = float(np.abs(col).max())
        if max_abs > 0:
            coords[:, i] = col / max_abs

    points = [
        {
            "id": data["id"][j],
            "statement": data["statement"][j],
            "x": float(coords[j, 0]),
            "y": float(coords[j, 1]),
        }
        for j in range(len(data["id"]))
    ]
    return {"points": points}
