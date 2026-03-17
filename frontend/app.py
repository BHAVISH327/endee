from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import requests
import streamlit as st


API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")


def api_get(path: str) -> Any:
    r = requests.get(f"{API_URL}{path}", timeout=30)
    r.raise_for_status()
    return r.json()


def api_post(path: str, json_body: Dict[str, Any]) -> Any:
    r = requests.post(f"{API_URL}{path}", json=json_body, timeout=60)
    r.raise_for_status()
    return r.json()


def api_post_multipart(path: str, data: Dict[str, str], file_bytes: bytes, filename: str, content_type: str) -> Any:
    files = {"file": (filename, file_bytes, content_type)}
    r = requests.post(f"{API_URL}{path}", data=data, files=files, timeout=300)
    r.raise_for_status()
    return r.json()


st.set_page_config(page_title="KnowledgeDock", layout="wide")
st.title("KnowledgeDock")
st.caption("A real-world RAG product using Endee vector DB + semantic search + memory + personalization.")


with st.sidebar:
    st.subheader("Connection")
    st.write(f"API: `{API_URL}`")
    if st.button("Check health"):
        try:
            h = api_get("/health")
            st.success("Healthy")
            st.json(h)
        except Exception as e:
            st.error(str(e))

    st.subheader("User")
    users = []
    try:
        users = api_get("/users")
    except Exception:
        users = []

    user_ids = [u["user_id"] for u in users] if users else []
    selected_user = st.selectbox("Select user", options=user_ids, index=0 if user_ids else None)

    with st.expander("Create / update user", expanded=not bool(user_ids)):
        new_user_id = st.text_input("user_id", value="u_demo")
        new_display = st.text_input("display_name", value="Demo User")
        if st.button("Save user"):
            try:
                api_post("/users", {"user_id": new_user_id, "display_name": new_display})
                st.success("Saved. Refresh sidebar.")
            except Exception as e:
                st.error(str(e))

    st.subheader("Workspace")
    index_name = st.text_input("Endee index name", value=os.getenv("DEFAULT_ENDEE_INDEX", "kb_copilot"))


tab_ingest, tab_search, tab_chat = st.tabs(["Upload data", "Semantic search", "Chat (RAG)"])


with tab_ingest:
    st.subheader("Upload PDFs or text files")
    st.write("Each upload is chunked, embedded, and stored in Endee with metadata + filters per user.")
    up = st.file_uploader("Choose a file", type=["pdf", "txt", "md", "log"])
    if st.button("Ingest") and up is not None:
        if not selected_user:
            st.error("Create/select a user first.")
        else:
            try:
                resp = api_post_multipart(
                    "/ingest",
                    data={"user_id": selected_user, "index_name": index_name},
                    file_bytes=up.getvalue(),
                    filename=up.name,
                    content_type=up.type or "application/octet-stream",
                )
                st.success("Ingested")
                st.json(resp)
            except Exception as e:
                st.error(str(e))


with tab_search:
    st.subheader("Semantic search (not keywords)")
    q = st.text_input("Search query", value="How do I create an index and insert vectors?")
    k = st.slider("Top K", min_value=3, max_value=20, value=8)
    if st.button("Search"):
        if not selected_user:
            st.error("Create/select a user first.")
        else:
            try:
                resp = api_post("/search", {"user_id": selected_user, "index_name": index_name, "query": q, "k": k})
                hits = resp.get("hits", [])
                st.write(f"Results: **{len(hits)}**")
                for i, h in enumerate(hits, start=1):
                    with st.expander(f"[{i}] {h['source']} (sim={h['similarity']:.3f})", expanded=i <= 2):
                        st.code(h["preview"])
                        cols = st.columns(3)
                        if cols[0].button("Click", key=f"click_{h['chunk_id']}"):
                            api_post("/feedback", {"user_id": selected_user, "index_name": index_name, "chunk_id": h["chunk_id"], "action": "click"})
                            st.toast("Logged click")
                        if cols[1].button("Upvote", key=f"up_{h['chunk_id']}"):
                            api_post("/feedback", {"user_id": selected_user, "index_name": index_name, "chunk_id": h["chunk_id"], "action": "upvote"})
                            st.toast("Logged upvote")
                        if cols[2].button("Downvote", key=f"down_{h['chunk_id']}"):
                            api_post("/feedback", {"user_id": selected_user, "index_name": index_name, "chunk_id": h["chunk_id"], "action": "downvote"})
                            st.toast("Logged downvote")
            except Exception as e:
                st.error(str(e))


with tab_chat:
    st.subheader("RAG chat with memory + citations")
    st.write("The agent rewrites your query, retrieves with Endee filters, re-ranks using your behavior signals, then answers with citations.")
    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    for m in st.session_state["messages"]:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    prompt = st.chat_input("Ask a question about your uploaded docs…")
    if prompt:
        if not selected_user:
            st.error("Create/select a user first.")
        else:
            st.session_state["messages"].append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                with st.spinner("Thinking…"):
                    try:
                        resp = api_post("/chat", {"user_id": selected_user, "index_name": index_name, "message": prompt})
                        answer = resp.get("answer", "")
                        st.markdown(answer)
                        sources = resp.get("sources", [])
                        if sources:
                            st.markdown("**Sources**")
                            for i, s in enumerate(sources, start=1):
                                st.write(f"[{i}] `{s['source']}` sim={s['similarity']:.3f} chunk_id={s['chunk_id']}")
                                st.code(s["preview"])
                        st.session_state["messages"].append({"role": "assistant", "content": answer})
                    except Exception as e:
                        st.error(str(e))

