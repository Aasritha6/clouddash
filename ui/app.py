import os
import streamlit as st
import requests

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="CloudDash Support", page_icon="☁️", layout="centered")

st.title("CloudDash Customer Support")

# Initialize conversation
if "conversation_id" not in st.session_state:
    try:
        response = requests.post(f"{API_URL}/conversations")
        if response.status_code == 200:
            st.session_state.conversation_id = response.json()["conversation_id"]
            st.session_state.messages = []
        else:
            st.error("Failed to start conversation. Is the API running?")
            st.stop()
    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to the API. Make sure 'uvicorn api.main:app' is running on port 8000.")
        st.stop()

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "meta" in message:
            with st.expander("Details"):
                st.json(message["meta"])

# React to user input
if prompt := st.chat_input("How can I help you today?"):
    # Display user message in chat message container
    st.chat_message("user").markdown(prompt)
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.spinner("Agent is typing..."):
        try:
            resp = requests.post(
                f"{API_URL}/conversations/{st.session_state.conversation_id}/messages",
                json={"message": prompt}
            )
            if resp.status_code == 200:
                data = resp.json()
                bot_reply = data["content"]
                
                meta = {
                    "agent": data["agent_name"],
                    "confidence": data["confidence"],
                    "status": data["conversation_status"],
                }
                if data.get("citations"):
                    meta["citations"] = data["citations"]
                if data.get("guardrail_flags"):
                    meta["guardrail_flags"] = data["guardrail_flags"]
                    
                # Display assistant response in chat message container
                with st.chat_message("assistant"):
                    st.markdown(bot_reply)
                    with st.expander(f"Processed by: {data['agent_name']}"):
                        st.json(meta)
                # Add assistant response to chat history
                st.session_state.messages.append({"role": "assistant", "content": bot_reply, "meta": meta})
            else:
                st.error(f"Error from API: {resp.text}")
        except requests.exceptions.ConnectionError:
            st.error("Lost connection to the API.")
