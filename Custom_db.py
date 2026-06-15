import numpy as np
import json
import os


class VectorDB:
    def __init__(self):
        self.ids = []           # unique ids: ["0", "1", "2", ...]
        self.documents = []     # original text: ["Employees get 12 leaves...", ...]
        self.vectors = []       # numpy arrays: [array([0.23, -0.11, ...]), ...]

    # ─────────────────────────────────────
    # ADD
    # ─────────────────────────────────────
    def add(self, id: str, text: str, vector: list):
        if id in self.ids:
            print(f"[WARNING] ID '{id}' already exists. Skipping.")
            return

        self.ids.append(id)
        self.documents.append(text)
        self.vectors.append(np.array(vector, dtype=np.float32))

    # ─────────────────────────────────────
    # COSINE SIMILARITY
    # ─────────────────────────────────────
    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        Formula: cos(θ) = (A · B) / (|A| × |B|)

        Returns:
            float between -1.0 and 1.0
            1.0  → same meaning
            0.0  → unrelated
           -1.0  → opposite meaning
        """
        dot_product = np.dot(vec1, vec2)
        magnitude = np.linalg.norm(vec1) * np.linalg.norm(vec2)

        if magnitude == 0:
            return 0.0

        return float(dot_product / magnitude)

    # ─────────────────────────────────────
    # SEARCH
    # ─────────────────────────────────────
    def search(self, query_vector: list, top_k: int = 3) -> list[dict]:
        """
        Returns:
            list of dicts: [{"id": ..., "text": ..., "score": ...}, ...]
            sorted by score (highest first)
        """
        if not self.vectors:
            print("[WARNING] DB is empty!")
            return []

        query_vec = np.array(query_vector, dtype=np.float32)

        results = []
        for i, doc_vec in enumerate(self.vectors):
            score = self._cosine_similarity(query_vec, doc_vec)
            results.append({
                "id": self.ids[i],
                "text": self.documents[i],
                "score": round(score, 4)
            })

        results.sort(key=lambda x: x["score"], reverse=True)

        return results[:top_k]

    # ─────────────────────────────────────
    # SAVE: DB in JSON file
    # ─────────────────────────────────────
    def save(self, filepath: str = "mydb.json"):
        data = {
            "ids": self.ids,
            "documents": self.documents,
            "vectors": [v.tolist() for v in self.vectors]  # numpy → plain list
        }
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)

        print(f"[DB] {len(self.documents)} documents saved → {filepath}")

    # ─────────────────────────────────────
    # LOAD: From JSON file
    # ─────────────────────────────────────
    def load(self, filepath: str = "mydb.json") -> bool:
        
        if not os.path.exists(filepath):
            print(f"[DB] No saved DB found at '{filepath}'. Fresh start!")
            return False

        with open(filepath, "r") as f:
            data = json.load(f)

        self.ids = data["ids"]
        self.documents = data["documents"]
        self.vectors = [np.array(v, dtype=np.float32) for v in data["vectors"]]

        print(f"[DB] Loaded {len(self.documents)} documents from '{filepath}'")
        return True

    # ─────────────────────────────────────
    # DELETE: Doc from DB
    # ─────────────────────────────────────
    def delete(self, id: str) -> bool:
        if id not in self.ids:
            print(f"[DB] ID '{id}' not found.")
            return False

        idx = self.ids.index(id)
        self.ids.pop(idx)
        self.documents.pop(idx)
        self.vectors.pop(idx)

        print(f"[DB] Document '{id}' deleted.")
        return True

    # ─────────────────────────────────────
    # INFO: DB's Satus
    # ─────────────────────────────────────
    def info(self):
        print(f"\n{'='*40}")
        print(f"  VectorDB Status")
        print(f"{'='*40}")
        print(f"  Total documents : {len(self.documents)}")
        if self.vectors:
            print(f"  Vector size     : {len(self.vectors[0])} dimensions")
        print(f"{'='*40}\n")

    def __len__(self):
        return len(self.documents)

    def __repr__(self):
        return f"VectorDB(documents={len(self.documents)})"