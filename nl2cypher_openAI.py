import os, re
from typing import List, Dict, Tuple
from dotenv import load_dotenv

# Prefer new package if installed; fallback to community
try:
    from langchain_community.graphs import Neo4jGraph  # pip install -U langchain-neo4j
except Exception:
    from langchain_community.graphs import Neo4jGraph
from langchain_neo4j import Neo4jGraph, GraphCypherQAChain
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
load_dotenv()

graph = Neo4jGraph(
    url=os.getenv("NEO4J_URL"),
    username=os.getenv("NEO4J_USERNAME"),
    password=os.getenv("NEO4J_PASSWORD"),
    enhanced_schema=False,
)

llm = ChatOpenAI(model="gpt-4o", temperature=0)

WRITE_INTENT = re.compile(
    r"\b(delete|detach|drop|truncate|reset|remove|update|set|merge|create|insert|import|export)\b",
    re.IGNORECASE,
)



CY_TEMPLATE = """You are a Cypher generator.
Return ONLY a valid Cypher statement. No prose, no explanation, no markdown fences.

Use ONLY relationships/properties from this schema:
{schema}

GRANULARITY (important):
- If both car_make (brand/manufacturer) and car_model exist and the question does
  NOT explicitly say “by model” or name a specific model, aggregate by car_make.
  Treat “cars” as brands. Group by car_make.
- Only group by car_model when the question explicitly mentions model(s).

ALIASES (important):
- Do NOT use generic aliases like x or y.
- Always alias the grouped key using its property name (e.g., car_make, car_model).
- When aggregating a property, alias back to that property name:
  e.g., AVG(price) AS price. If multiple metrics collide, use agg-prefixed names
  (avg_price, max_price, min_price, sum_price).
- For COUNT(*), use AS count.

OUTPUT SHAPE (absolute):
- Your Cypher MUST return exactly two columns:
  RETURN <category_or_date> AS x, <numeric_metric> AS y
- Always include ORDER BY and LIMIT:
  - If x is a category/string: ORDER BY y DESC LIMIT 10
  - If x is a date/time: ORDER BY x ASC

METRICS:
- When ranking “by price” and no aggregation is specified, use AVG(price) AS price.
- If the user specifies max/min/sum/avg, use that aggregation and alias accordingly
  (max_price, min_price, sum_price, avg_price) if needed to avoid name collisions.

GENERAL:
- If no metric is specified use COUNT(*) AS count.
- “top N …” → ORDER BY the metric alias DESC LIMIT N.
- The RETURN must include any property values used in filtering.
- Normalize grouping keys to avoid dupes (e.g., toUpper(trim(car_make))) but alias
  the normalized value back as car_make (or the original property name).
- Use WHERE for filters from the question.

Question:
{question}
"""

cy_prompt = PromptTemplate(input_variables=["schema", "question"], template=CY_TEMPLATE)

def _schema_string() -> str:
    # Handle both old/new Neo4jGraph variants
    s = getattr(graph, "schema", None)
    if callable(s):
        try:
            return s()
        except Exception:
            pass
    if isinstance(s, str) and s.strip():
        return s
    get_schema = getattr(graph, "get_schema", None)
    if callable(get_schema):
        return get_schema()
    return str(s or "")

def strip_code_fences(txt: str) -> str:
    if not txt:
        return ""
    txt = re.sub(r"^\s*```(?:cypher)?\s*", "", txt, flags=re.IGNORECASE | re.MULTILINE)
    txt = re.sub(r"\s*```\s*$", "", txt, flags=re.MULTILINE)
    return txt.strip()

def is_plausible_cypher(s: str) -> bool:
    if not s or len(s.split()) < 2:
        return False
    return bool(re.search(r"\b(MATCH|CALL|WITH|UNWIND|RETURN|CYPHER)\b", s, re.IGNORECASE))

def infer_chart_config(rows: List[Dict]) -> Dict:
    if not rows:
        return {"x": "x", "y": "y", "possible_charts": ["bar", "line"], "data": []}
    keys = list(rows[0].keys())
    x_key = "x" if "x" in keys else keys[0]
    y_keys: List[str] = []
    if "y" in keys:
        y_keys.append("y")
    for i in range(1, 6):
        k = f"y{i}"
        if k in keys:
            y_keys.append(k)
    if not y_keys:
        numc = [k for k in keys if isinstance(rows[0].get(k), (int, float))]
        y_keys = numc[:2] or ([keys[1]] if len(keys) > 1 else [keys[0]])
    sample_x = rows[0].get(x_key)
    is_dateish = isinstance(sample_x, str) and ("-" in sample_x or "/" in sample_x or len(sample_x) in (7, 10))
    possible = ["grouped_bar", "stacked_bar", "bar"] if len(y_keys) > 1 else (["line", "bar"] if is_dateish else ["bar", "pie", "donut"])
    keep = [x_key] + y_keys
    data = [{k: r.get(k) for k in keep} for r in rows]
    return {"x": x_key, "y": y_keys[0] if len(y_keys) == 1 else y_keys, "possible_charts": possible, "data": data}

def gen_cypher(question: str) -> str:
    schema = _schema_string()
    prompt = cy_prompt.format(schema=schema, question=question)
    resp = llm.invoke(prompt)
    cypher = strip_code_fences(getattr(resp, "content", "") or str(resp))
    return cypher

def run_analytics(question: str) -> Tuple[str, List[Dict], Dict]:
    cypher = gen_cypher(question)
    if not is_plausible_cypher(cypher):
        raise ValueError(f"Invalid/empty Cypher generated: {cypher!r}")
    rows = graph.query(cypher)
    config = infer_chart_config(rows)
    return cypher, rows, config

# Backward-compat: export a 'chain' symbol so old imports don't break.
# (Not required by the new flow.)
try:
    # from langchain.chains import GraphCypherQAChain
    chain = GraphCypherQAChain.from_llm(
        llm=llm,
        graph=graph,
        cypher_prompt=cy_prompt,
        verbose=False,
        allow_dangerous_requests=True,
        return_intermediate_steps=True,
    )
except Exception:
    chain = None

if __name__ == "__main__":
    q = "Show cars arriving to the bodyshop by date (x: date, y: count)"
    cy, rows, cfg = run_analytics(q)
    print("CYPHER:\n", cy)
    print("ROWS:", rows[:3])
    print("CONFIG:", cfg)