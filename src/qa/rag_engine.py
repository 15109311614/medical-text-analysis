"""RAG-based Medical Q&A engine with local knowledge base retrieval.

Uses scikit-learn TF-IDF + cosine similarity for offline embedding (no model
download required), with FAISS for efficient vector storage and search.
"""

import json
import os
import pickle
from typing import Dict, List, Optional, Tuple

import numpy as np
from openai import OpenAI

import config
from src.utils.logger import setup_logger

logger = setup_logger("qa.rag")


class RAGMedicalQA:
    """Medical Q&A with Retrieval-Augmented Generation using TF-IDF embeddings.

    Offline-first design — uses scikit-learn's TfidfVectorizer for Chinese medical
    text embedding, requiring no internet or model downloads.
    """

    def __init__(
        self,
        knowledge_base_dir: str = None,
        api_base_url: str = None,
    ):
        api_base_url = api_base_url or f"http://{config.API_HOST}:{config.API_PORT}/v1"
        self.client = OpenAI(base_url=api_base_url, api_key="local")
        self.kb_dir = knowledge_base_dir or os.path.join(
            config.BASE_DIR, "data", "knowledge_base"
        )
        self.vectorizer = None  # TfidfVectorizer instance
        self.documents: List[dict] = []
        self.embeddings_matrix: np.ndarray = None  # L2-normalized TF-IDF numpy matrix
        self._loaded = False

    def _ensure_vectorizer(self):
        if self.vectorizer is not None:
            return
        # Check if a saved vectorizer exists
        vec_path = os.path.join(self.kb_dir, "tfidf_vectorizer.pkl")
        if os.path.exists(vec_path):
            with open(vec_path, "rb") as f:
                self.vectorizer = pickle.load(f)
            logger.info("Loaded saved TF-IDF vectorizer.")
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vectorizer = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(2, 4),
                max_features=2048,
                lowercase=False,
            )
            logger.info("Created new TF-IDF vectorizer (char_wb, 2-4 grams).")

    def _ensure_index(self):
        if self._loaded:
            return
        docs_path = os.path.join(self.kb_dir, "documents.json")
        emb_path = os.path.join(self.kb_dir, "embeddings.npy")

        if os.path.exists(emb_path) and os.path.exists(docs_path):
            try:
                self.embeddings_matrix = np.load(emb_path)
                with open(docs_path, "r", encoding="utf-8") as f:
                    self.documents = json.load(f)
                self._ensure_vectorizer()
                self._loaded = True
                logger.info(
                    f"Loaded knowledge base: {len(self.documents)} documents, "
                    f"embeddings shape: {self.embeddings_matrix.shape}"
                )
            except Exception as e:
                logger.error(f"Failed to load knowledge base: {e}")
        else:
            logger.warning(
                "Knowledge base not found. Run scripts/build_knowledge_base.py first."
            )

    def build_knowledge_base(
        self,
        documents: List[dict],
        rebuild: bool = False,
    ) -> int:
        """Build or rebuild the TF-IDF knowledge base.

        Args:
            documents: List of {"id": str, "title": str, "content": str, ...} dicts.
            rebuild: Force rebuild even if index exists.

        Returns:
            Number of documents indexed.
        """
        os.makedirs(self.kb_dir, exist_ok=True)
        docs_path = os.path.join(self.kb_dir, "documents.json")
        emb_path = os.path.join(self.kb_dir, "embeddings.npy")
        vec_path = os.path.join(self.kb_dir, "tfidf_vectorizer.pkl")

        if os.path.exists(emb_path) and not rebuild:
            logger.info("Knowledge base already exists, loading it.")
            self._ensure_index()
            return len(self.documents)

        self._ensure_vectorizer()

        texts = [doc.get("content", "") for doc in documents]

        logger.info(f"Fitting TF-IDF vectorizer on {len(texts)} documents...")
        embeddings = self.vectorizer.fit_transform(texts)
        embeddings_dense = embeddings.toarray().astype(np.float32)

        from sklearn.preprocessing import normalize
        embeddings_dense = normalize(embeddings_dense, norm="l2")

        logger.info(f"TF-IDF embeddings: {embeddings_dense.shape}")

        with open(vec_path, "wb") as f:
            pickle.dump(self.vectorizer, f)
        np.save(emb_path, embeddings_dense)
        self.embeddings_matrix = embeddings_dense

        self.documents = documents
        with open(docs_path, "w", encoding="utf-8") as f:
            json.dump(documents, f, ensure_ascii=False, indent=2)

        self._loaded = True
        logger.info(f"Knowledge base built: {len(documents)} documents, dim={embeddings_dense.shape[1]}")
        return len(documents)

    def _tfidf_retrieve(self, query: str, top_k: int) -> List[Tuple[dict, float]]:
        """Retrieve using TF-IDF cosine similarity (no FAISS required)."""
        if self.embeddings_matrix is None or not self.documents:
            return []

        query_vec = self.vectorizer.transform([query]).toarray().astype(np.float32)
        from sklearn.preprocessing import normalize
        query_vec = normalize(query_vec, norm="l2")

        scores = np.dot(self.embeddings_matrix, query_vec.T).flatten()
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            if scores[idx] > 0 and idx < len(self.documents):
                results.append((self.documents[idx], float(scores[idx])))
        return results

    def retrieve(
        self, query: str, top_k: int = 5
    ) -> List[Tuple[dict, float]]:
        """Retrieve top-k relevant documents using TF-IDF + cosine similarity.

        Returns:
            List of (document_dict, relevance_score) tuples.
        """
        self._ensure_index()
        if not self._loaded:
            return []

        self._ensure_vectorizer()
        if self.vectorizer is None:
            return []

        # Use TF-IDF numpy search (fast enough for <10k docs)
        return self._tfidf_retrieve(query, top_k)

    def generate_answer(
        self,
        question: str,
        entities_context: dict = None,
        top_k: int = 5,
        stream: bool = False,
    ) -> str:
        """Generate an answer using RAG with source attribution.

        Args:
            question: User's natural language question.
            entities_context: Optional dict of already-extracted entities.
            top_k: Number of knowledge base documents to retrieve.
            stream: Whether to stream response.

        Returns:
            Answer string with source citations, or generator if stream=True.
        """
        retrieved = self.retrieve(question, top_k=top_k)

        context_parts = []

        if entities_context:
            ent_str = json.dumps(entities_context, ensure_ascii=False, indent=2)
            context_parts.append(f"【当前病历分析结果】\n{ent_str}")

        if retrieved:
            kb_texts = []
            for i, (doc, score) in enumerate(retrieved):
                src_id = doc.get("id", f"kb_{i}")
                src_title = doc.get("title", "未知文档")
                content = doc.get("content", "")[:500]
                kb_texts.append(
                    f"[来源{src_id}] {src_title}\n{content}"
                )
            context_parts.append(
                "【医学知识库参考】\n" + "\n---\n".join(kb_texts)
            )

        context = "\n\n".join(context_parts) if context_parts else (
            "无相关上下文可用。"
        )

        rag_system_prompt = """你是一个专业的医学知识问答助手。请基于患者病历分析结果和知识库参考信息回答用户问题。

【回答规则 - 必须严格遵守】
1. 诊断以病历中的疾病列表为准，不要自行推翻或替换
2. 病历中有明确数据时优先采用病历，知识库仅作补充解释
3. 知识库检索到的内容可能与患者无关，不要强行套用
4. 回答结构化：先回答用户问题，再用知识库内容补充背景知识
5. 对术语简要解释，引用知识库时标注 [来源: doc_id]
6. 如涉及医学建议注明"仅供参考，不构成诊疗意见"
7. 病历和知识库都无法回答时，明确告知"未找到相关信息" """

        messages = [
            {"role": "system", "content": rag_system_prompt},
            {"role": "system", "content": f"可用上下文：\n\n{context}"},
            {"role": "user", "content": question},
        ]

        if stream:
            return self._stream_response(messages)

        response = self.client.chat.completions.create(
            model="deepseek-r1-distill-qwen-1.5b",
            messages=messages,
            temperature=0.3,
            max_tokens=1024,
        )
        return response.choices[0].message.content

    def _stream_response(self, messages):
        stream = self.client.chat.completions.create(
            model="deepseek-r1-distill-qwen-1.5b",
            messages=messages,
            temperature=0.3,
            max_tokens=1024,
            stream=True,
        )
        for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    def get_kb_status(self) -> dict:
        """Get knowledge base status info."""
        self._ensure_index()
        return {
            "loaded": self._loaded,
            "document_count": len(self.documents),
            "has_embeddings": self.vectorizer is not None,
            "kb_directory": self.kb_dir,
            "model": "TF-IDF (char_wb 2-4 gram, offline)",
        }
