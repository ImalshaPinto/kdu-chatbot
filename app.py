"""Streamlit interface for the ontology-enhanced counselling chatbot."""

import streamlit as st

from src.config import AVAILABLE_GENERATION_MODELS
from src.pipeline import run_pipeline


st.set_page_config(page_title="General Sir John Kotelawala Defence University Counselling Support", page_icon="KDU", layout="wide")

st.title("General Sir John Kotelawala Defence University Counselling Support")
st.caption(
    "This assistant answers from KDU student handbook and FAQ extracts and labelled general guidance. It is not a diagnosis or therapy service. "
    "Everything runs locally. Chat history is kept only for this session and is not saved to disk."
)

with st.sidebar:
    st.subheader("Chat settings")
    model = st.selectbox("Ollama model", list(dict.fromkeys(AVAILABLE_GENERATION_MODELS)))
    ontology_enabled = st.toggle("Use ontology", value=True)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "trace" not in st.session_state:
    st.session_state.trace = None
if "pending_original" not in st.session_state:
    st.session_state.pending_original = None

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("sources"):
            st.markdown("**Sources used**")
            for source in message["sources"]:
                chunk_ids = ", ".join(source["chunk_ids"])
                st.markdown(
                    f"- {source['title']} ({source['source']}) - chunks: {chunk_ids}"
                )

prompt = st.chat_input("Ask about KDU student handbook information")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    effective_prompt = prompt
    if st.session_state.pending_original:
        effective_prompt = f"{st.session_state.pending_original} {prompt}"

    history = [
        {"role": item["role"], "content": item["content"]}
        for item in st.session_state.messages[:-1]
    ]
    try:
        result = run_pipeline(
            effective_prompt,
            history=history,
            ontology_enabled=ontology_enabled,
            model=model,
        )
    except Exception as error:
        result = None
        result_message = f"The local chat pipeline could not run: {error}"
        sources = []

    if result is not None:
        result_message = result.answer
        sources = result.sources
        st.session_state.trace = result.trace

    needs_clarification = bool(
        st.session_state.trace
        and st.session_state.trace.get("needs_clarification")
    )
    if needs_clarification:
        st.session_state.pending_original = effective_prompt
    else:
        st.session_state.pending_original = None

    st.session_state.messages.append({
        "role": "assistant",
        "content": result_message,
        "sources": sources,
    })
    with st.chat_message("assistant"):
        st.markdown(result_message)
        if sources:
            st.markdown("**Sources used**")
            for source in sources:
                chunk_ids = ", ".join(source["chunk_ids"])
                st.markdown(
                    f"- {source['title']} ({source['source']}) - chunks: {chunk_ids}"
                )

if st.session_state.trace:
    with st.expander("Show pipeline"):
        trace = st.session_state.trace
        st.markdown("**Safety result**")
        st.json(trace["safety"])
        st.markdown("**Detected concepts**")
        st.json(trace["detected_concepts"])
        st.markdown("**Ontology facts**")
        st.json(trace["ontology_facts"])
        st.markdown("**Chunks with scores**")
        st.json(trace["chunks"])
        st.markdown("**Final prompt**")
        st.code(trace["final_prompt"] or "No generation prompt was used.", language="text")
        st.markdown("**Model and response time**")
        st.write(f"Model: {trace['model']}")
        st.write(f"Response time: {trace['response_time_seconds']:.3f} seconds")
