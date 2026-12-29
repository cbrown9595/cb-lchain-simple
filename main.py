"""Tiny LangChain demo: an order helper. No LLM, no real database.

    chain = read | branch --+--> get_status   (tool)
                            +--> cancel_order (tool)
                            +--> help text
"""

import re
from operator import itemgetter

from langchain_core.runnables import RunnableBranch, RunnableLambda
from langchain_core.tools import tool

# Hardcoded "database". Changes last until the program exits.
ORDERS = {
    "101": {"item": "Keyboard", "status": "processing"},
    "102": {"item": "Monitor", "status": "shipped"},
    "103": {"item": "Mouse", "status": "delivered"},
}


# --- Tools: plain functions that LangChain can describe and call ---

@tool
def get_status(order_id: str) -> str:
    """Look up the status of an order."""
    order = ORDERS.get(order_id)
    if not order:
        return f"I can't find order {order_id}."
    return f"Order {order_id} ({order['item']}) is {order['status']}."


@tool
def cancel_order(order_id: str) -> str:
    """Cancel an order that is still processing."""
    order = ORDERS.get(order_id)
    if not order:
        return f"I can't find order {order_id}."
    if order["status"] != "processing":
        return f"Order {order_id} is {order['status']}, so it can't be cancelled."
    order["status"] = "cancelled"
    return f"Order {order_id} ({order['item']}) is now cancelled."


# --- Chain ---

def read(message: str) -> dict:
    """Pull the order number and the intent out of what the user typed."""
    text = message.lower()
    number = re.search(r"\d+", text)
    order_id = number.group() if number else ""

    if not order_id:
        intent = "help"
    elif "cancel" in text:
        intent = "cancel"
    else:
        intent = "status"
    return {"order_id": order_id, "intent": intent}


def help_user(_: dict) -> str:
    return "Give me an order number, e.g. 'where is 102?' or 'cancel 101'."


# Pick one path by intent; the last argument is the default.
branch = RunnableBranch(
    (lambda x: x["intent"] == "status", itemgetter("order_id") | get_status),
    (lambda x: x["intent"] == "cancel", itemgetter("order_id") | cancel_order),
    RunnableLambda(help_user),
)

chain = RunnableLambda(read) | branch


if __name__ == "__main__":
    print("Order helper. Type 'quit' to exit.")
    while True:
        try:
            message = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if message.lower() in {"quit", "exit"}:
            break
        print("Bot:", chain.invoke(message))
