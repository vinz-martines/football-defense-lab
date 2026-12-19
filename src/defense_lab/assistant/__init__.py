"""A small assistant that answers questions about the defensive table through tool calls.

The language model never computes or remembers a number: it picks a tool, the tool computes
from the data, and the model words the result. ``tools`` holds the tools, ``agent`` the loop,
``ollama_client`` one concrete model backend and ``evaluation`` a small scored question set.
"""
