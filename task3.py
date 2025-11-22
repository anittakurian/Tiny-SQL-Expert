import sqlite3
import re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "Qwen/Qwen2-1.5B-Instruct"

FORBIDDEN_KEYWORDS = ["DROP", "DELETE", "UPDATE", "INSERT", "ALTER"]


#MODEL LOADING (SLM)
def load_model():
    print(f"🔄 Loading model: {MODEL_NAME} (CPU)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float32,      
        device_map={"": "cpu"},
    )
    model.eval()
    print("✅ Model loaded.\n")
    return tokenizer, model


tokenizer, model = load_model()


def generate_llm_text(prompt: str, max_new_tokens: int = 160) -> str:
    """
    Greedy decoding, no sampling, for stable output on small models.
    """
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=768)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False, 
        )
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    prompt_stripped = prompt.strip()
    if text.startswith(prompt_stripped):
        text = text[len(prompt_stripped):].strip()
    return text.strip()



#SQLITE SCHEMA

def setup_database():
    conn = sqlite3.connect(":memory:")
    cur = conn.cursor()
    cur.executescript("""
    CREATE TABLE Users(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT
    );

    CREATE TABLE Products(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        price REAL
    );

    CREATE TABLE Orders(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        product_id INTEGER,
        order_date TEXT,
        FOREIGN KEY(user_id) REFERENCES Users(id),
        FOREIGN KEY(product_id) REFERENCES Products(id)
    );
    """)
    return conn, cur


conn, cursor = setup_database()

SCHEMA_TEXT = """\
Users(id, name)
Orders(id, user_id, product_id, order_date)
Products(id, name, price)
"""



#INTENT DETECTION

def extract_keywords(query: str):
    """
    Rule-based keyword extractor from raw query.
    Detect only words/phrases present in query.
    """
    q = query.lower()
    candidates = [
        "order date",
        "user name",
        "how many",
        "order",
        "date",
        "user",
        "product",
        "price",
        "cost",
        "count",
    ]
    found = []

    for kw in ["order date", "user name", "how many"]:
        if kw in q:
            found.append(kw)
    for kw in candidates:
        if kw in ["order date", "user name", "how many"]:
            continue
        if kw in q:
            found.append(kw)

    return list(dict.fromkeys(found))



KEYWORD_COLUMN_PRIORITY = {
    "order date": ("Orders.order_date", 10),
    "order":      ("Orders.id",         7),
    "user name":  ("Users.name",        9),
    "user":       ("Users.name",        6),
    "product":    ("Products.name",     8),
    "price":      ("Products.price",    8),
    "cost":       ("Products.price",    8),
}


def map_keywords_to_columns(keywords, query: str):
    """
    Map detected keywords to schema-aware columns using weighted priorities.
    Remove redundant/irrelevant ones based on query context.
    """
    scores = {}
    q = query.lower()


    for kw in keywords:
        if kw in KEYWORD_COLUMN_PRIORITY:
            col, wt = KEYWORD_COLUMN_PRIORITY[kw]
            scores[col] = scores.get(col, 0) + wt

    if not scores:
        return ["Orders.id"]


    mentions_product = "product" in q
    mentions_user = "user" in q or "user name" in q
    filtered = {}
    for col, sc in scores.items():
        table, colname = col.split(".")
        if mentions_product and not mentions_user and table == "Users":
            continue
        if mentions_user and not mentions_product and table == "Products":
            continue
        filtered[col] = sc

    if not filtered:
        filtered = scores

    sorted_cols = sorted(filtered.items(), key=lambda x: x[1], reverse=True)
    selected = [col for col, sc in sorted_cols if sc > 0]

    if mentions_user and mentions_product:
        if "Users.name" not in selected:
            selected.append("Users.name")
        if "Products.name" not in selected:
            selected.append("Products.name")

    if "order" in q and not any(c.startswith("Orders.") for c in selected):
        selected.insert(0, "Orders.id")

    return selected or ["Orders.id"]


def infer_tables_from_columns(columns):
    tables = sorted({col.split(".")[0] for col in columns})
    return tables or ["Orders"]


def detect_aggregation(query: str):
    q = query.lower()
    if "how many" in q or "count" in q:
        return "COUNT"
    return None


def detect_order_by(query: str):
    q = query.lower()
    if "sorted" in q or "order by" in q:
        return True
    return False


#PROMPT BUILDING

def build_generation_prompt(question: str, columns, tables, aggregation, need_order_by: bool):
    """
    Prompt engineering:
    - Few-shot: we give one or two examples inline.
    - Provide schema + intent hints.
    - Force output: single SELECT ...;
    """
    columns_str = ", ".join(columns)
    tables_str = ", ".join(tables)

    example_block = """
Example 1:
Schema:
Users(id, name)
Orders(id, user_id, product_id, order_date)
Products(id, name, price)

Question: "List all product names and prices"
SQL: SELECT Products.name, Products.price FROM Products;

Example 2:
Question: "Show all orders with user name and product name sorted by order id"
SQL: SELECT Orders.id, Users.name, Products.name
FROM Orders
JOIN Users ON Users.id = Orders.user_id
JOIN Products ON Products.id = Orders.product_id
ORDER BY Orders.id;
"""

    order_hint = "true" if need_order_by else "false"

    prompt = f"""
You are a tiny SQL expert. You convert English questions into valid SQLite SELECT queries.

Only use this schema:
{SCHEMA_TEXT}

{example_block}

Now, generate SQL for the following question.

Question: "{question}"

Intent hints (from a rule-based system):
- Suggested tables: {tables_str}
- Suggested columns: {columns_str}
- Aggregation: {aggregation}
- Needs ORDER BY Orders.id: {order_hint}

Rules:
1. Use ONLY tables and columns from the schema.
2. Use explicit JOINs for relationships:
   - Orders.user_id = Users.id
   - Orders.product_id = Products.id
3. Only output a single SQL query, starting with SELECT and ending with a semicolon.
4. Do NOT include any explanation or text outside the SQL.
5. Do NOT use table aliases (no T1, no U, no P).
6. If Aggregation is COUNT, use COUNT(Orders.id) or another Orders.* column.

SQL:
"""
    return prompt.strip()


def build_correction_prompt(question: str, bad_sql: str, error_msg: str):
    prompt = f"""
You are fixing an invalid SQL query for this schema:

{SCHEMA_TEXT}

The user's question was:
"{question}"

The previous SQL attempt was:
{bad_sql}

SQLite error:
{error_msg}

Task:
- Fix the SQL so that it is syntactically valid for this schema.
- Use proper JOINs (Orders.user_id = Users.id, Orders.product_id = Products.id).
- Use only columns from the schema.
- Do NOT use table aliases.
- Output ONLY the corrected SQL query, starting with SELECT and ending with a semicolon.
- No explanation, no markdown.

Corrected SQL:
"""
    return prompt.strip()



#SQL VALIDATION


def extract_first_select(sql_text: str) -> str | None:
    """
    Extract the first 'SELECT ... ;' block from model text.
    """
    match = re.search(r"(SELECT[\s\S]+?;)", sql_text, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return None


def contains_forbidden(sql: str) -> bool:
    upper = sql.upper()
    return any(bad in upper for bad in FORBIDDEN_KEYWORDS)


def validate_sql(sql: str, cur: sqlite3.Cursor):
    """
    Step 2: Check forbidden words + basic syntax with EXPLAIN QUERY PLAN.
    """
    if contains_forbidden(sql):
        return False, "Forbidden keyword detected (DROP/DELETE/UPDATE/INSERT/ALTER)"

    try:
        cur.execute("EXPLAIN QUERY PLAN " + sql)
        return True, None
    except Exception as e:
        return False, str(e)


# MAIN + SELF-CORRECTION LOOP

def nl_to_sql(question: str, max_retries: int = 1, debug: bool = True) -> str:
    """
    Main entry point:
    - Builds rule-based hints (keywords, columns, tables, aggregation).
    - Uses SLM to generate SQL.
    - Validates + self-corrects if needed.

    Final returned value is ONLY the SQL string (Requirement 4).
    """

    keywords = extract_keywords(question)
    columns = map_keywords_to_columns(keywords, question)
    tables = infer_tables_from_columns(columns)
    aggregation = detect_aggregation(question)
    need_order_by = detect_order_by(question)

    if debug:
        print("\n" + "=" * 70)
        print("🟣 QUESTION:", question)
        print("=" * 70)
        print("🧠 Keywords:", keywords)
        print("🧠 Columns (hint):", columns)
        print("🧠 Tables (hint):", tables)
        print("🧠 Aggregation:", aggregation)
        print("🧠 Needs ORDER BY Orders.id:", need_order_by)

    gen_prompt = build_generation_prompt(question, columns, tables, aggregation, need_order_by)
    gen_output = generate_llm_text(gen_prompt)
    candidate_sql = extract_first_select(gen_output) or gen_output

    if debug:
        print("\n🔵 First SQL candidate from model:")
        print(candidate_sql)

    is_valid, err = validate_sql(candidate_sql, cursor)
    if is_valid:
        if debug:
            print("✅ First attempt VALID.\n")
        return candidate_sql

    if debug:
        print(f"⚠ First attempt INVALID: {err}")
        print("🔁 Entering self-correction loop...")

    #Self-correction
    attempts = 0
    current_sql = candidate_sql

    while attempts < max_retries:
        attempts += 1
        corr_prompt = build_correction_prompt(question, current_sql, err)
        corr_output = generate_llm_text(corr_prompt)
        corrected_sql = extract_first_select(corr_output) or corr_output

        if debug:
            print(f"\n🟠 Correction attempt #{attempts}:")
            print(corrected_sql)

        is_valid, err = validate_sql(corrected_sql, cursor)
        if is_valid:
            if debug:
                print("✅ Correction attempt VALID.\n")
            return corrected_sql

        current_sql = corrected_sql

    if debug:
        print("❌ All attempts failed. Returning last SQL anyway.\n")
    return current_sql


# DEMO


if __name__ == "__main__":
    test_queries = [
        "List all product names and prices",
        "Show all orders with user name and product name sorted by order id",
        "Show order dates along with user names",
        "How many orders exist",
    ]

    for q in test_queries:
        final_sql = nl_to_sql(q, max_retries=2, debug=True)
        print("💎 FINAL SQL OUT:", final_sql)
        print("-" * 70)
