"""Five realistic multi-table DuckDB databases with deterministic sample rows.

Each database deliberately includes realistic edge cases (NULLs, refunded/cancelled
rows, zero-match parent rows for LEFT JOINs, ties, and self-references) so execution
verification actually catches buggy SQL queries.
"""

from pathlib import Path

import duckdb

# Optional registry for external SQLite databases (e.g., Spider's 169 .sqlite files).
_SQLITE_DB_DIR: Path | None = None
_SQLITE_DDLS: dict[str, str] = {}

SCHEMAS: dict[str, dict[str, str]] = {
    "ecommerce": {
        "ddl": """
CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    name VARCHAR,
    city VARCHAR,
    signup_date DATE
);
CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    product_name VARCHAR,
    category VARCHAR,
    price DOUBLE
);
CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER,
    order_date DATE,
    status VARCHAR, -- 'completed', 'refunded', 'cancelled'
    amount DOUBLE
);
CREATE TABLE order_items (
    order_item_id INTEGER PRIMARY KEY,
    order_id INTEGER,
    product_id INTEGER,
    quantity INTEGER,
    unit_price DOUBLE
);
""".strip(),
        "seed_sql": """
INSERT INTO customers VALUES
    (1, 'Aarav', 'Bengaluru', DATE '2024-11-10'),
    (2, 'Diya', 'Mumbai', DATE '2025-01-15'),
    (3, 'Kabir', 'Bengaluru', DATE '2025-02-20'),
    (4, 'Meera', 'Delhi', DATE '2024-08-05'),
    (5, 'Rohan', 'Mumbai', DATE '2025-03-01'); -- zero orders

INSERT INTO products VALUES
    (10, 'Laptop Stand', 'Accessories', 40.0),
    (11, 'Mechanical Keyboard', 'Accessories', 120.0),
    (12, 'USB-C Monitor', 'Displays', 300.0),
    (13, 'Desk Lamp', 'Lighting', 50.0); -- never in a completed order

INSERT INTO orders VALUES
    (100, 1, DATE '2025-03-02', 'completed', 340.0),
    (101, 1, DATE '2025-03-05', 'refunded', 120.0),
    (102, 2, DATE '2025-03-06', 'completed', 240.0),
    (103, 3, DATE '2025-03-07', 'cancelled', 50.0),
    (104, 4, DATE '2025-03-08', 'completed', 120.0),
    (105, 2, DATE '2025-03-09', 'completed', NULL); -- missing amount

INSERT INTO order_items VALUES
    (1, 100, 12, 1, 300.0),
    (2, 100, 10, 1, 40.0),
    (3, 101, 11, 1, 120.0),
    (4, 102, 11, 2, 120.0),
    (5, 103, 13, 1, 50.0),
    (6, 104, 10, 3, 40.0);
""",
    },
    "saas": {
        "ddl": """
CREATE TABLE accounts (
    account_id INTEGER PRIMARY KEY,
    company_name VARCHAR,
    country VARCHAR
);
CREATE TABLE subscriptions (
    sub_id INTEGER PRIMARY KEY,
    account_id INTEGER,
    plan_name VARCHAR, -- 'starter', 'pro', 'enterprise'
    status VARCHAR,    -- 'active', 'churned'
    mrr DOUBLE
);
CREATE TABLE usage_events (
    event_id INTEGER PRIMARY KEY,
    account_id INTEGER,
    event_type VARCHAR,
    event_date DATE
);
CREATE TABLE invoices (
    invoice_id INTEGER PRIMARY KEY,
    account_id INTEGER,
    invoice_date DATE,
    amount DOUBLE,
    paid BOOLEAN
);
""".strip(),
        "seed_sql": """
INSERT INTO accounts VALUES
    (1, 'Acme Labs', 'IN'),
    (2, 'BrightData', 'US'),
    (3, 'CloudNine', 'IN'),
    (4, 'DormantCo', 'UK'); -- active sub, zero usage

INSERT INTO subscriptions VALUES
    (1, 1, 'pro', 'active', 200.0),
    (2, 2, 'enterprise', 'active', 1000.0),
    (3, 3, 'pro', 'churned', 200.0),
    (4, 4, 'starter', 'active', 50.0),
    (5, 3, 'starter', 'churned', 50.0);

INSERT INTO usage_events VALUES
    (1, 1, 'login', DATE '2025-03-01'),
    (2, 1, 'export', DATE '2025-03-02'),
    (3, 2, 'login', DATE '2025-03-02'),
    (4, 2, 'api_call', DATE '2025-03-03'),
    (5, 3, 'login', DATE '2025-02-15');

INSERT INTO invoices VALUES
    (1, 1, DATE '2025-02-01', 200.0, TRUE),
    (2, 2, DATE '2025-02-01', 1000.0, TRUE),
    (3, 1, DATE '2025-03-01', 200.0, FALSE),
    (4, 4, DATE '2025-03-01', 50.0, FALSE),
    (5, 2, DATE '2025-03-01', 1000.0, TRUE);
""",
    },
    "school": {
        "ddl": """
CREATE TABLE students (
    student_id INTEGER PRIMARY KEY,
    name VARCHAR,
    grade INTEGER
);
CREATE TABLE courses (
    course_id INTEGER PRIMARY KEY,
    title VARCHAR
);
CREATE TABLE enrollments (
    student_id INTEGER,
    course_id INTEGER
);
CREATE TABLE exams (
    exam_id INTEGER PRIMARY KEY,
    student_id INTEGER,
    course_id INTEGER,
    score DOUBLE -- NULL means absent
);
""".strip(),
        "seed_sql": """
INSERT INTO students VALUES
    (1, 'Ananya', 10),
    (2, 'Bharat', 10),
    (3, 'Charu', 11),
    (4, 'Dev', 11);

INSERT INTO courses VALUES
    (10, 'Math'),
    (11, 'Physics'),
    (12, 'History'); -- zero enrollments

INSERT INTO enrollments VALUES
    (1, 10), (1, 11),
    (2, 10), (2, 11),
    (3, 10),
    (4, 11); -- enrolled, no exam taken

INSERT INTO exams VALUES
    (1, 1, 10, 92.0),
    (2, 1, 11, 88.0),
    (3, 2, 10, 92.0), -- tie with Ananya in Math
    (4, 2, 11, NULL), -- absent
    (5, 3, 10, 76.0);
""",
    },
    "hospital": {
        "ddl": """
CREATE TABLE patients (
    patient_id INTEGER PRIMARY KEY,
    patient_name VARCHAR,
    age INTEGER
);
CREATE TABLE doctors (
    doctor_id INTEGER PRIMARY KEY,
    doctor_name VARCHAR,
    specialty VARCHAR
);
CREATE TABLE appointments (
    appointment_id INTEGER PRIMARY KEY,
    patient_id INTEGER,
    doctor_id INTEGER,
    appt_date DATE,
    status VARCHAR -- 'completed', 'cancelled'
);
CREATE TABLE bills (
    bill_id INTEGER PRIMARY KEY,
    appointment_id INTEGER,
    amount DOUBLE,
    paid BOOLEAN
);
""".strip(),
        "seed_sql": """
INSERT INTO patients VALUES
    (1, 'Isha', 34),
    (2, 'Karan', 52),
    (3, 'Lata', 28);

INSERT INTO doctors VALUES
    (1, 'Dr. Nair', 'Cardiology'),
    (2, 'Dr. Rao', 'Orthopedics'),
    (3, 'Dr. Sen', 'Cardiology'); -- zero appointments

INSERT INTO appointments VALUES
    (1, 1, 1, DATE '2025-03-01', 'completed'),
    (2, 1, 2, DATE '2025-03-04', 'completed'),
    (3, 2, 1, DATE '2025-03-05', 'completed'),
    (4, 3, 2, DATE '2025-03-06', 'cancelled');

INSERT INTO bills VALUES
    (1, 1, 1500.0, TRUE),
    (2, 2, 900.0, FALSE),
    (3, 3, 1800.0, TRUE),
    (4, 4, 300.0, FALSE);
""",
    },
    "hr": {
        "ddl": """
CREATE TABLE departments (
    dept_id INTEGER PRIMARY KEY,
    dept_name VARCHAR
);
CREATE TABLE employees (
    emp_id INTEGER PRIMARY KEY,
    emp_name VARCHAR,
    dept_id INTEGER,
    manager_id INTEGER -- NULL for top manager
);
CREATE TABLE salaries (
    emp_id INTEGER PRIMARY KEY,
    base_salary DOUBLE,
    bonus DOUBLE -- NULL if no bonus
);
CREATE TABLE projects (
    project_id INTEGER PRIMARY KEY,
    project_name VARCHAR,
    dept_id INTEGER,
    status VARCHAR, -- 'active', 'completed'
    budget DOUBLE
);
""".strip(),
        "seed_sql": """
INSERT INTO departments VALUES
    (1, 'Engineering'),
    (2, 'Marketing'),
    (3, 'Legal'); -- zero employees

INSERT INTO employees VALUES
    (1, 'Neha', 1, NULL),
    (2, 'Om', 1, 1),
    (3, 'Priya', 1, 1),
    (4, 'Qasim', 2, NULL),
    (5, 'Ritu', 2, 4);

INSERT INTO salaries VALUES
    (1, 180000.0, 20000.0),
    (2, 120000.0, 10000.0),
    (3, 120000.0, NULL),
    (4, 150000.0, 15000.0),
    (5, 90000.0, NULL);

INSERT INTO projects VALUES
    (1, 'Search v2', 1, 'active', 180000.0),
    (2, 'Data Lake', 1, 'active', 90000.0),
    (3, 'Legacy API', 1, 'completed', 50000.0),
    (4, 'Brand Refresh', 2, 'active', 120000.0);
""",
    },
}


def register_sqlite_dir(db_dir: str | Path, ddls: dict[str, str]) -> None:
    """Register a folder of `<db_id>/<db_id>.sqlite` files alongside their DDLs."""
    global _SQLITE_DB_DIR
    _SQLITE_DB_DIR = Path(db_dir)
    _SQLITE_DDLS.update(ddls)


def get_sqlite_path(schema_name: str) -> Path | None:
    """Return the path to a registered SQLite database file, if present."""
    if _SQLITE_DB_DIR is None:
        return None
    candidate = _SQLITE_DB_DIR / schema_name / f"{schema_name}.sqlite"
    return candidate if candidate.exists() else None


def get_ddl(schema_name: str) -> str:
    """Return the CREATE TABLE DDL string for a built-in DuckDB or registered SQLite DB."""
    if schema_name in SCHEMAS:
        return SCHEMAS[schema_name]["ddl"]
    if schema_name in _SQLITE_DDLS:
        return _SQLITE_DDLS[schema_name]
    raise KeyError(f"Unknown schema: {schema_name}")


def create_connection(schema_name: str) -> duckdb.DuckDBPyConnection:
    """Create a fresh in-memory DuckDB database with external file/network access disabled."""
    con = duckdb.connect(database=":memory:")
    con.execute(SCHEMAS[schema_name]["ddl"])
    con.execute(SCHEMAS[schema_name]["seed_sql"])
    con.execute("SET enable_external_access = false;")
    return con
