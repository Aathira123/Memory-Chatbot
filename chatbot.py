"""
Chatbot with Memory — Core Logic
----------------------------------
Two types of memory in LangChain:

1. Buffer Memory   → stores every message verbatim
                    👍 Perfect recall  👎 Gets very long quickly

2. Summary Memory  → summarises old messages to save space
                    👍 Handles long conversations  👎 Might lose small details

This file builds both chains and exposes a simple chat() function.
"""

from langchain_openai import ChatOpenAI
from langchain_classic.chains import ConversationChain
from langchain_classic.memory import ConversationBufferMemory, ConversationSummaryMemory  # noqa: these still work via langchain compat layer
from langchain_classic.prompts import PromptTemplate
import tiktoken

SUMMARY_PROMPT = PromptTemplate(
    input_variables=["summary", "new_lines"],
    template="""Summarise the conversation below as a single cohesive paragraph, without distinguishing between who said what.

Current summary:
{summary}

New conversation:
{new_lines}

Updated summary:"""
)



def get_buffer_chain() -> ConversationChain:
    """
    Create a conversation chain that remembers EVERY message word-for-word.
    Good for short chats where you want nothing to be forgotten.
    """
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)

    # ConversationBufferMemory appends each message to a running list
    memory = ConversationBufferMemory()

    # ConversationChain ties the LLM + memory together.
    # It automatically adds the conversation history to each prompt.
    return ConversationChain(llm=llm, memory=memory, verbose=False)


def get_summary_chain() -> ConversationChain:
    """
    Create a conversation chain that compresses old messages into a short summary.
    Good for long conversations — uses fewer tokens over time.
    """
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)

    # ConversationSummaryMemory uses another LLM call to summarise history.
    # It needs an llm= argument because summarising is itself an LLM task.
    memory = ConversationSummaryMemory(llm=ChatOpenAI(model="gpt-3.5-turbo"), prompt=SUMMARY_PROMPT)

    return ConversationChain(llm=llm, memory=memory, verbose=False)


def chat(chain: ConversationChain, user_message: str) -> str:
    """
    Send a message to the conversation chain and return the assistant's reply.
    The chain automatically updates its memory after each call.
    """
    # .predict() is the simplest way to get a string response from a ConversationChain
    response = chain.predict(input=user_message)
    return response

def get_token_count(chain: ConversationChain) -> int:
    """
    Count the tokens that actually get injected into the next prompt.

    - Buffer mode: every raw message, verbatim — this is exactly what
      ConversationBufferMemory hands to the LLM each turn.
    - Summary mode: just the summary text — ConversationSummaryMemory never
      sends raw history to the LLM once it's been folded into the summary,
      so counting chat_memory.messages on top of it would double-count.
    """
    memory = chain.memory

    if isinstance(memory, ConversationSummaryMemory):
        return chain.llm.get_num_tokens(memory.buffer) if memory.buffer else 0

    return sum(chain.llm.get_num_tokens(m.content) for m in memory.chat_memory.messages)

def get_raw_history_token_count(chain: ConversationChain) -> int:
    """
    Count tokens in the raw message history, regardless of memory type.

    Used to answer "how many tokens would buffer mode be using right now?" —
    even a summary chain keeps its full chat_memory.messages around (it's
    never trimmed), so this works for both chain types and is the basis for
    the buffer-vs-summary comparison shown in the UI.
    """
    memory = chain.memory
    return sum(chain.llm.get_num_tokens(m.content) for m in memory.chat_memory.messages)

def summarize_into_new_chain(old_messages: list) -> ConversationChain:
    """
    Build a fresh summary chain and immediately compress a list of existing
    messages (e.g. from a buffer chain) into its summary.
 
    Without this step, copying old messages straight into a new
    ConversationSummaryMemory's chat_memory leaves `.buffer` empty until the
    *next* turn triggers a summarisation — so the summary view (and the token
    count) would briefly look wrong right after switching modes.
    """
    new_chain = get_summary_chain()
    memory = new_chain.memory
 
    # Pair up messages into (human, ai) turns and summarise them now.
    for i in range(0, len(old_messages) - 1, 2):
        human_msg, ai_msg = old_messages[i], old_messages[i + 1]
        memory.save_context(
            {"input": human_msg.content},
            {"response": ai_msg.content},
        )
    # save_context() already appends to chat_memory as it goes, so memory.buffer
    # is now a real summary and memory.chat_memory holds the same raw messages.
    return new_chain