"""
Chatbot with Memory — Streamlit UI
-------------------------------------
A chat interface with a toggle to switch between two memory modes:
- Buffer Memory (remembers everything verbatim)
- Summary Memory (compresses old messages into a short summary)
"""

import streamlit as st
from langchain_classic.memory import ConversationSummaryMemory,ConversationBufferMemory
from chatbot import get_buffer_chain, get_summary_chain, chat,get_token_count,summarize_into_new_chain,get_raw_history_token_count


MAX_TOKENS = 16,385  # gpt-3.5-turbo context window
MAX_TOKEN_TESTING = 500
WARNING_THRESHOLD = 0.70
AUTO_SWITCH_THRESHOLD = 0.80

token_placeholder = st.sidebar.empty()
def render_token_budget(placeholder):
    with placeholder.container():
        st.subheader("📊 Token Budget")
        
        if "chain" not in st.session_state or st.session_state.chain is None:
            st.metric(label="🟢 Healthy", value="0 tokens used")
            st.caption(f"Model context window: {MAX_TOKENS} tokens (gpt-3.5-turbo)")
            st.markdown(f"""
                <div style="background-color: #e0e0e0; border-radius: 10px; height: 20px;">
                    <div style="width: 0%; background-color: #00c853; height: 20px; border-radius: 10px;">
                    </div>
                </div>
            """, unsafe_allow_html=True)
            return

        token_count = get_token_count(st.session_state.chain)
        token_ratio = token_count / MAX_TOKENS

        if token_ratio < WARNING_THRESHOLD:
            status = "🟢 Healthy"
            color = "#00c853"
        elif token_ratio < AUTO_SWITCH_THRESHOLD:
            status = "🟡 Warning"
            color = "#ffd600"
        else:
            status = "🔴 Critical"
            color = "#d50000"

        pct = int(token_ratio * 100)

        st.metric(label=status, value=f"{token_count:,} tokens used")
        st.caption(f"Model context window: {MAX_TOKENS} tokens (gpt-3.5-turbo)")
        st.markdown(f"""
            <div style="background-color: #e0e0e0; border-radius: 10px; height: 20px;">
                <div style="width: {pct}%; background-color: {color}; height: 20px; border-radius: 10px;">
                </div>
            </div>
        """, unsafe_allow_html=True)
        if isinstance(st.session_state.chain.memory, ConversationSummaryMemory):
            buffer_equivalent = get_raw_history_token_count(st.session_state.chain)
            saved = buffer_equivalent - token_count
            if buffer_equivalent > 0:
                st.caption(
                    f"💡 Buffer mode would be at **{buffer_equivalent:,} tokens** right now — "
                    f"Summary mode is saving **{saved:,} tokens** ({int(saved / buffer_equivalent * 100)}% smaller)."
                )
        


    

st.set_page_config(page_title="🧠 Memory Chatbot", page_icon="🧠")
render_token_budget(token_placeholder)

st.title("🧠 Chatbot with Memory")
st.write("Chat with an AI that actually remembers what you said!")

options = ["Buffer (remembers everything)", "Summary (compresses history)"]

if "current_mode" not in st.session_state:
    st.session_state.current_mode = "Buffer (remembers everything)"
# --- Memory mode selector ---
memory_mode = st.radio(
    "Choose memory type:",
    options,
    index=options.index(st.session_state.current_mode),
    horizontal=True,
)

if st.session_state.current_mode != memory_mode:
    # Mode changed — clear history and rebuild the chain
    st.session_state.current_mode = memory_mode
    st.session_state.chain = None
    st.session_state.chat_history = []
    st.info("🔄 Memory mode changed — chat history cleared.")

# --- Initialise session state on first run ---
if "chain" not in st.session_state or st.session_state.chain is None:
    if "Buffer" in memory_mode:
        st.session_state.chain = get_buffer_chain()
    else:
        st.session_state.chain = get_summary_chain()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of {"role": "user"/"assistant", "content": "..."}

# --- Display chat history ---
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# --- Chat input at the bottom ---
user_input = st.chat_input("Type a message...")

if user_input:
    # Show user message immediately
    st.session_state.chat_history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)

        # Get assistant response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            reply = chat(st.session_state.chain, user_input)
            token_count = get_token_count(st.session_state.chain)

        st.write(reply)

    # Save assistant reply to history BEFORE any potential rerun, or it's lost
    st.session_state.chat_history.append({"role": "assistant", "content": reply})

    if token_count/MAX_TOKENS>=AUTO_SWITCH_THRESHOLD and "Buffer" in st.session_state.current_mode:
        old_messages = st.session_state.chain.memory.chat_memory.messages
        new_chain = summarize_into_new_chain(old_messages)
        st.session_state.chain = new_chain
        st.session_state.current_mode = "Summary (compresses history)"
        st.session_state.show_auto_switch_warning = True  # display it after rerun
        st.rerun()

    render_token_budget(token_placeholder)

# --- Show current memory contents in an expander ---
with st.expander("🔍 View memory"):
    memory = st.session_state.chain.memory
    if isinstance(memory,ConversationSummaryMemory):
        summary = memory.buffer
        st.write(summary if summary else "No summary yet — start chatting!")
        # Buffer memory stores a list of messages
        messages = memory.chat_memory.messages
    elif isinstance(memory,ConversationBufferMemory):
        messages=memory.chat_memory.messages
        if messages:
            for msg in messages:
                 st.write(f"**{msg.type}:** {msg.content}")
        else:
            st.write("Memory is empty — start chatting!")

        

