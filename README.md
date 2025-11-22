# Tiny SQL Expert – Small Language Model NL2SQL

This project implements **Option 3: The "Tiny" SQL Expert (SLM Optimization)**.

It uses a **small language model (< 4B parameters)** combined with **rule-based intent scaffolding** and a **validation + self-correction loop** to convert natural language questions into safe **SQLite `SELECT` queries** over a small e-commerce-style schema.



## 🧩 Chosen Task

- **Task:** Option 3 – The "Tiny" SQL Expert (Small Language Model Optimization)
- **Goal:**
  - Convert English questions into SQL queries.
  - Use **schema-aware hints** extracted from natural language.
  - Validate & correct SQL using runtime feedback and model-based refinement.
  - Maintain **safety constraints** by rejecting destructive SQL operations
    (`DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`).



## 🗄️ Database Schema

This project creates an in-memory SQLite database with three related tables:


Users(id, name)
Orders(id, user_id, product_id, order_date)
Products(id, name, price)

## 🚀 How to Set Up & Run Locally

### **1. Clone the repository**


git clone https://github.com/<your-username>/tiny-sql-expert.git
cd tiny-sql-expert


### **2. Create and activate a virtual environment**

**Windows (PowerShell):**


python -m venv .venv
.venv\Scripts\Activate.ps1


**macOS / Linux:**


python3 -m venv .venv
source .venv/bin/activate


### **3. Install dependencies**


pip install -r requirements.txt


### **4. Run the project**


python task3.py


### Expected Output

You will see terminal logs such as:


🔄 Loading model: Qwen/Qwen2-1.5B-Instruct (CPU)...
✅ Model loaded.


🟣 QUESTION: Show all orders with user name and product name sorted by order id

🧠 Keywords: ['order', 'user name', 'product']
...

💎 FINAL SQL OUT: SELECT Orders.id, Users.name, Products.name ... ;




## 🤖 Why These Libraries & Model?

### **torch**

* Required to run the transformer model backend efficiently on **CPU**.
* Stable and widely supported.

### **transformers**

* Enables easy loading and inference of instruction-tuned models.
* Provides convenient APIs for tokenization and text generation.

### **Qwen/Qwen2-1.5B-Instruct**

* **Under the 4B size limit**, satisfying the assignment requirement.
* Instruction-tuned, making it better at structured tasks like NL→SQL.
* Lightweight enough to run **entirely on CPU without CUDA**.
* Strong reasoning ability relative to model size → reliable SQL generation.

### **SQLite (`sqlite3`)**

* Fast, serverless, in-memory execution.
* Allows safe real-time SQL validation via `EXPLAIN QUERY PLAN`.

### **Why this approach works**

Combining **rule-based scaffolding** with **LLM generation** reduces hallucinations and increases accuracy while staying fully offline and efficient.




## ✨ Final Notes

This project demonstrates how **small language models can be optimized** via:

* **Prompt engineering**
* **Intent extraction**
* **Self-correcting loops**
* **Runtime SQL validation**

Even with a tiny model on CPU, we achieve high reliability without expensive compute.