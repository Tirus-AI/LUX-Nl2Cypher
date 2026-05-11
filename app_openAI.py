from flask import Flask, jsonify, request, render_template_string, redirect, url_for
from flask_cors import CORS
from nl2cypher_openAI import chain, gen_cypher, graph, infer_chart_config, is_plausible_cypher
import re
import math, json, decimal, datetime
from flask import Response

app = Flask(__name__)

history = []

CORS(
    app,
    resources={r"/*": {"origins": [
        "*",
    ]}},
    supports_credentials=False,
)
def add_cors_headers(resp):
    origin = request.headers.get("Origin", "*")
    resp.headers.setdefault("Access-Control-Allow-Origin", origin)
    resp.headers.setdefault("Vary", "Origin")
    resp.headers.setdefault("Access-Control-Allow-Headers", "Content-Type, Authorization, Accept")
    resp.headers.setdefault("Access-Control-Allow-Methods", "POST, OPTIONS")
    return resp

def extract_answer(text: str) -> str:
    if not text:
        return ""
    # Case 1: use "Answer:" marker if present
    if "Answer:" in text:
        return text.split("Answer:", 1)[1].strip()
    # Case 2: quoted AI text at the end of Neo4j error messages
    m = re.search(r'"([^"]{5,})"\s*(?:\^)?\s*}?$', text, re.S)
    if m:
        return m.group(1).strip()
    # Case 3: strip obvious {code:...}{message:...} clutter
    text = re.sub(r'\{code:[^}]+\}|\{message:[^}]+\}', '', text)
    return text.strip()

@app.route("/", methods=["POST", "OPTIONS"])
def generate_cypher():
    if request.method == "OPTIONS":
        return ("", 204)
    data = request.get_json(silent=True) or {}
    q = (data.get("question") or "").strip()
    if not q:
        return jsonify(result="Please enter a question about the graph."), 200
    try:
        out = chain.invoke(q) or {}
        full = (out.get("result") or out.get("answer") or "").strip()
        print(full)
        return jsonify(result=extract_answer(full)), 200
    except Exception as e:
        safe = extract_answer(str(e)) or "I couldn't process that. Please try rephrasing."
        return jsonify(result=safe), 200

def _to_jsonable(x):
    if isinstance(x, float):
        # turn NaN/Inf into null
        if math.isnan(x) or math.isinf(x):
            return None
        return x
    if isinstance(x, (decimal.Decimal,)):
        return float(x)
    if isinstance(x, (datetime.datetime, datetime.date)):
        return x.isoformat()
    if isinstance(x, dict):
        return {str(k): _to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [_to_jsonable(v) for v in x]
    return x  # str, int, bool, None, etc.

def safe_jsonify(**payload):
    safe = _to_jsonable(payload)
    # allow_nan=False ensures we never leak NaN/Inf
    return Response(
        json.dumps(safe, ensure_ascii=False, allow_nan=False),
        mimetype="application/json"
    )

@app.route("/analytics", methods=["POST", "OPTIONS"])
def analytics():
    if request.method == "OPTIONS":
        return ("", 204)

    body = request.get_json(silent=True) or {}
    q = (body.get("question") or "").strip()
    if not q:
        return safe_jsonify(intent="analytics", error="Missing 'question'", config=None), 400

    try:
        cypher = gen_cypher(q)
        if not is_plausible_cypher(cypher):
            return safe_jsonify(
                intent="analytics",
                error="Generated empty/invalid Cypher.",
                cypher=cypher,
                config=None
            ), 200

        rows = graph.query(cypher)               # e.g. list[dict]
        config = infer_chart_config(rows)        # build your { x, y, data, ... }

        # IMPORTANT: sanitize before returning
        return safe_jsonify(intent="analytics", cypher=cypher, config=config), 200

    except Exception as e:
        return safe_jsonify(
            intent="analytics",
            error=str(e),
            config=None,
            cypher=locals().get("cypher", "")
        ), 200
    
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)