"""
Custom tool-calling definitions for the LangGraph demo agents.

These are intentionally simple, in-memory "tools" that stand in for a real
POS / booking / inventory integration. In a production build, swap the
bodies of these functions for real API calls (POS system, PMS, EHR, CRM)
while keeping the same @tool signatures — the LangGraph agent nodes in
engine/graph.py can then bind them with `llm.bind_tools([...])`.
"""

from __future__ import annotations

from langchain_core.tools import tool


_DEMO_MENU = {
    "vietnamese cold coffee": {"price_inr": 180, "tags": ["strong", "sweet", "signature"]},
    "caramel cold brew": {"price_inr": 190, "tags": ["sweet", "cold"]},
    "espresso": {"price_inr": 120, "tags": ["strong"]},
    "belgian waffle": {"price_inr": 220, "tags": ["sweet", "food"]},
    "banana oat muffin": {"price_inr": 140, "tags": ["vegan", "food"]},
}

_DEMO_INVENTORY = {
    "blue cotton shirt (m)": 12,
    "blue cotton shirt (l)": 3,
    "running shoes (9)": 0,
    "running shoes (10)": 5,
}


@tool
def lookup_menu_item(item_name: str) -> str:
    """Look up price and tags for a café/restaurant menu item by name."""
    entry = _DEMO_MENU.get(item_name.strip().lower())
    if not entry:
        return f"No exact match for '{item_name}'. Try one of: {', '.join(_DEMO_MENU)}"
    return f"{item_name.title()}: ₹{entry['price_inr']}, tags: {', '.join(entry['tags'])}"


@tool
def recommend_menu_items(preference_tag: str) -> str:
    """Recommend menu items matching a preference tag such as 'sweet', 'strong', or 'vegan'."""
    matches = [name.title() for name, data in _DEMO_MENU.items() if preference_tag.lower() in data["tags"]]
    if not matches:
        return f"Nothing tagged '{preference_tag}' in the demo menu."
    return f"Recommended for '{preference_tag}': {', '.join(matches)}"


@tool
def check_stock(item_name: str) -> str:
    """Check live stock count for a retail inventory item by name."""
    key = item_name.strip().lower()
    if key not in _DEMO_INVENTORY:
        return f"No exact match for '{item_name}' in demo inventory."
    qty = _DEMO_INVENTORY[key]
    return f"{item_name}: {qty} units in stock" if qty > 0 else f"{item_name}: out of stock"


ALL_TOOLS = [lookup_menu_item, recommend_menu_items, check_stock]
