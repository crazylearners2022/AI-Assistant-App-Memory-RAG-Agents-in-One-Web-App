"""Video 7's agent, with search_docs wired to the real retrieval from Video 6."""
import json

from config import MAX_STEPS, MODEL, REASONING_EFFORT, TEMPERATURE
from rag import retrieve

ORDERS = {
    "1042": {"status": "shipped", "shipped_on": "2026-11-05", "eta_days": 4},
    "1043": {"status": "processing", "shipped_on": None, "eta_days": None},
}

ALLOWED_CALC_CHARS = set("0123456789+-*/(). ")


def get_order_status(order_id):
    order = ORDERS.get(str(order_id))
    if not order:
        return {"error": f"No order found with id {order_id}"}
    return order


def calculate(expression):
    if not isinstance(expression, str) or any(c not in ALLOWED_CALC_CHARS for c in expression):
        return {"error": "Expression contains disallowed characters."}
    if len(expression) > 100 or "**" in expression:
        # '**' could build a gigantic number and freeze the app, so we don't allow powers.
        return {"error": "Expression is too long or uses '**' (powers are not supported)."}
    try:
        value = eval(expression, {"__builtins__": {}}, {})
    except Exception as exc:
        return {"error": f"Could not evaluate expression: {exc}"}
    # Strip IEEE float artifacts so 4999 * 0.18 is 899.82, not 899.8199999999999.
    if isinstance(value, float):
        value = round(value, 10)
        if value == int(value):
            value = int(value)
    return {"result": value}


def search_docs(query, client, index):
    """Real retrieval from Video 6. Returns the chunks AND their source file names."""
    if not isinstance(query, str) or not query.strip():
        return {"error": "query must be a non-empty string"}
    results = retrieve(client, index, query)
    return {"results": [{"source": r["source"], "text": r["text"]} for r in results]}


tool_specs = [
    {
        "type": "function",
        "function": {
            "name": "get_order_status",
            "description": "Look up the status of a customer order by its order id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The order id to look up, for example '1042'.",
                    }
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a basic arithmetic expression and return the exact numeric result.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "An arithmetic expression using numbers and + - * / ( ).",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "Search the StudyNest support documents (refunds, shipping, accounts) for a policy or product question.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query, for example 'refund window annual plans'.",
                    }
                },
                "required": ["query"],
            },
        },
    },
]

SYSTEM_PROMPT = (
    "You are a helpful support assistant for StudyNest. "
    "For policy or product questions, call search_docs and answer ONLY from the text it returns. "
    "Cite the source file in square brackets, like [policies.txt]. "
    "If the documents do not contain the answer, say you don't know. "
    "Use get_order_status for orders and calculate for any arithmetic. "
    "Never invent order details. "
    "If a tool returns an error, report it clearly and do not guess."
)


def run_tool(tool_call, client, index):
    """The model only REQUESTS a tool. This function is where our code actually runs it."""
    name = tool_call.function.name
    try:
        args = json.loads(tool_call.function.arguments)
    except json.JSONDecodeError:
        return {"error": "Arguments were not valid JSON"}, {}
    if not isinstance(args, dict):
        return {"error": "Arguments must be a JSON object"}, {}

    if name == "get_order_status":
        func = get_order_status
    elif name == "calculate":
        func = calculate
    elif name == "search_docs":
        # Our code adds client and index; the model never sees or controls them.
        def func(**kwargs):
            return search_docs(client=client, index=index, **kwargs)
    else:
        return {"error": f"Unknown tool: {name}"}, args

    try:
        return func(**args), args
    except TypeError as e:
        return {"error": f"Bad arguments: {e}"}, args


def model_settings():
    """Build the optional settings, skipping any that are None."""
    settings = {}
    if TEMPERATURE is not None:
        settings["temperature"] = TEMPERATURE
    if REASONING_EFFORT is not None:
        settings["reasoning_effort"] = REASONING_EFFORT
    return settings


def run_agent(client, index, history, question, max_steps=MAX_STEPS):
    """Run the agent loop. `history` holds earlier {"role", "content"} messages (from memory).

    Returns {"answer": str, "tool_calls": [{"name", "args"}], "sources": [filenames]}.
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += history
    messages.append({"role": "user", "content": question})

    tool_log = []
    sources = []
    for _ in range(max_steps):
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tool_specs,
            **model_settings(),
        )
        msg = response.choices[0].message
        if not msg.tool_calls:
            return {"answer": msg.content or "", "tool_calls": tool_log, "sources": sources}
        messages.append(msg)
        for call in msg.tool_calls:
            result, args = run_tool(call, client, index)
            tool_log.append({"name": call.function.name, "args": args})
            for item in result.get("results", []):
                if item["source"] not in sources:
                    sources.append(item["source"])
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(result),
                }
            )
    return {
        "answer": "Sorry, I couldn't finish that in time.",
        "tool_calls": tool_log,
        "sources": sources,
    }
