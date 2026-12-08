
import streamlit as st
import requests


# Update this if the backend runs at a different address
BACKEND_URL = "http://localhost:7860"


st.set_page_config(
    page_title="AuroraStay Staff Assistant",
    page_icon="🏨",
    layout="wide"
)

st.title("🏨 AuroraStay Hotels Policy Assistant")
st.write(
    "Internal POC for hotel staff. Ask a question about AuroraStay policies "
    "and review the supporting policy text."
)


with st.sidebar:
    st.header("Response settings")

    k = st.slider(
        "Policy chunks to retrieve",
        min_value=1,
        max_value=10,
        value=4,
        help="More chunks can provide broader supporting policy context."
    )

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.1,
        help="Lower values produce more consistent policy answers."
    )

    max_tokens = st.slider(
        "Maximum answer length",
        min_value=64,
        max_value=2048,
        value=512,
        step=64
    )


response_type = st.radio(
    "Response mode",
    ["Answer only", "Answer + Supporting Sources"],
    horizontal=True
)

query = st.text_input(
    "Hotel policy question",
    placeholder="For example: At ASH-CHI Loop, what time is check-in?"
)


if st.button("Get answer", type="primary"):
    if not query.strip():
        st.warning("Enter a hotel policy question first.")
    else:
        if response_type == "Answer only":
            endpoint = "/v1/answer"
        else:
            endpoint = "/v1/answer_with_relevant_chunks"

        payload = {
            "query": query,
            "k": k,
            "model_name": "gpt-4o-mini",
            "temperature": temperature,
            "top_p": 1.0,
            "max_tokens": max_tokens
        }

        try:
            with st.spinner("Checking the hotel policy documents..."):
                response = requests.post(
                    f"{BACKEND_URL}{endpoint}",
                    json=payload,
                    timeout=120
                )

            if response.status_code == 200:
                result = response.json()

                st.subheader("Answer")
                st.write(result["answer"])

                if response_type == "Answer + Supporting Sources":
                    st.subheader("Supporting policy information")
                    for i, chunk in enumerate(
                        result.get("relevant_chunks", []),
                        start=1
                    ):
                        with st.expander(f"Source {i}"):
                            st.write(chunk)
            else:
                st.error(
                    f"The RAG API returned status {response.status_code}: "
                    f"{response.text[:500]}"
                )

        except requests.exceptions.RequestException as error:
            st.error(
                "Could not connect to the RAG API. Make sure the backend "
                f"is running. Details: {error}"
            )
