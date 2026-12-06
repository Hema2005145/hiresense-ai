from __future__ import annotations

from typing import Any

QUESTION_BANK: list[dict[str, Any]] = [
    # ── C++ ─────────────────────────────────────────────────────────────
    {
        "id": "cpp_1",
        "skill": "C++",
        "question": "Which C++ feature allows multiple functions with the same name but different parameter lists?",
        "options": ["Function Overloading", "Function Overriding", "Virtual Dispatch", "Friend Function"],
        "correct_answer": "Function Overloading",
        "difficulty": "easy",
    },
    {
        "id": "cpp_2",
        "skill": "C++",
        "question": "What is the purpose of a virtual destructor in a C++ base class?",
        "options": [
            "To ensure derived class destructors are called when deleting via a base pointer",
            "To prevent the class from being instantiated",
            "To allocate memory for the vtable on heap",
            "To speed up object construction"
        ],
        "correct_answer": "To ensure derived class destructors are called when deleting via a base pointer",
        "difficulty": "medium",
    },
    {
        "id": "cpp_3",
        "skill": "C++",
        "question": "Which smart pointer in modern C++ maintains unique ownership of a dynamically allocated object?",
        "options": ["std::unique_ptr", "std::shared_ptr", "std::weak_ptr", "std::auto_ptr"],
        "correct_answer": "std::unique_ptr",
        "difficulty": "easy",
    },

    # ── DSA ─────────────────────────────────────────────────────────────
    {
        "id": "dsa_1",
        "skill": "DSA",
        "question": "What is the worst-case time complexity of searching in a balanced Binary Search Tree (AVL / Red-Black)?",
        "options": ["O(log n)", "O(n)", "O(n log n)", "O(1)"],
        "correct_answer": "O(log n)",
        "difficulty": "easy",
    },
    {
        "id": "dsa_2",
        "skill": "DSA",
        "question": "Which algorithm is commonly used to find the shortest path between all pairs of vertices in a weighted graph?",
        "options": ["Floyd-Warshall Algorithm", "Kruskal's Algorithm", "Prim's Algorithm", "Kadane's Algorithm"],
        "correct_answer": "Floyd-Warshall Algorithm",
        "difficulty": "medium",
    },
    {
        "id": "dsa_3",
        "skill": "DSA",
        "question": "What data structure is typically used to implement Breadth-First Search (BFS) in a graph?",
        "options": ["Queue", "Stack", "Priority Queue", "Binary Heap"],
        "correct_answer": "Queue",
        "difficulty": "easy",
    },

    # ── OOPS ────────────────────────────────────────────────────────────
    {
        "id": "oops_1",
        "skill": "OOPS",
        "question": "Which OOP principle hides the internal representation and implementation details of an object?",
        "options": ["Encapsulation", "Inheritance", "Polymorphism", "Coupling"],
        "correct_answer": "Encapsulation",
        "difficulty": "easy",
    },
    {
        "id": "oops_2",
        "skill": "OOPS",
        "question": "In the SOLID design principles, what does the 'L' stand for?",
        "options": [
            "Liskov Substitution Principle",
            "Lazy Evaluation Principle",
            "Linear Dependency Principle",
            "Loose Coupling Principle"
        ],
        "correct_answer": "Liskov Substitution Principle",
        "difficulty": "medium",
    },
    {
        "id": "oops_3",
        "skill": "OOPS",
        "question": "When a subclass provides a specific implementation of a method already defined in its superclass, this is known as:",
        "options": ["Method Overriding", "Method Overloading", "Encapsulation", "Static Binding"],
        "correct_answer": "Method Overriding",
        "difficulty": "easy",
    },

    # ── Python ──────────────────────────────────────────────────────────
    {
        "id": "python_1",
        "skill": "Python",
        "question": "Which built-in Python data type is immutable?",
        "options": ["tuple", "list", "dict", "set"],
        "correct_answer": "tuple",
        "difficulty": "easy",
    },
    {
        "id": "python_2",
        "skill": "Python",
        "question": "What keyword is used in Python to turn a function into a generator?",
        "options": ["yield", "return", "generate", "async"],
        "correct_answer": "yield",
        "difficulty": "easy",
    },
    {
        "id": "python_3",
        "skill": "Python",
        "question": "In Python, what is the primary role of the Global Interpreter Lock (GIL)?",
        "options": [
            "Synchronizes execution of threads so only one thread executes Python bytecode at a time",
            "Locks files opened by multiple processes",
            "Prevents recursion depth errors",
            "Encrypts bytecode in memory"
        ],
        "correct_answer": "Synchronizes execution of threads so only one thread executes Python bytecode at a time",
        "difficulty": "medium",
    },

    # ── SQL ─────────────────────────────────────────────────────────────
    {
        "id": "sql_1",
        "skill": "SQL",
        "question": "Which SQL clause is used to filter the results of an aggregate function such as COUNT() or AVG()?",
        "options": ["HAVING", "WHERE", "GROUP BY", "ORDER BY"],
        "correct_answer": "HAVING",
        "difficulty": "easy",
    },
    {
        "id": "sql_2",
        "skill": "SQL",
        "question": "What type of JOIN returns all rows from the left table, and matched rows from the right table?",
        "options": ["LEFT JOIN", "INNER JOIN", "RIGHT JOIN", "FULL OUTER JOIN"],
        "correct_answer": "LEFT JOIN",
        "difficulty": "easy",
    },
    {
        "id": "sql_3",
        "skill": "SQL",
        "question": "Which normal form requires removing transitive functional dependencies?",
        "options": ["Third Normal Form (3NF)", "First Normal Form (1NF)", "Second Normal Form (2NF)", "BCNF"],
        "correct_answer": "Third Normal Form (3NF)",
        "difficulty": "medium",
    },

    # ── FastAPI ─────────────────────────────────────────────────────────
    {
        "id": "fastapi_1",
        "skill": "FastAPI",
        "question": "Which library does FastAPI utilize under the hood for request data validation and schema definitions?",
        "options": ["Pydantic", "Marshmallow", "Cerberus", "Django Forms"],
        "correct_answer": "Pydantic",
        "difficulty": "easy",
    },
    {
        "id": "fastapi_2",
        "skill": "FastAPI",
        "question": "How do you define a dependency injection provider in a FastAPI route handler function?",
        "options": [
            "Using Depends() in function parameter defaults",
            "Using the @dependency decorator",
            "Registering in settings.py",
            "Passing a GlobalContext instance"
        ],
        "correct_answer": "Using Depends() in function parameter defaults",
        "difficulty": "easy",
    },
    {
        "id": "fastapi_3",
        "skill": "FastAPI",
        "question": "FastAPI is built on top of which ASGI web framework for performance?",
        "options": ["Starlette", "Flask", "Tornado", "Twisted"],
        "correct_answer": "Starlette",
        "difficulty": "medium",
    },

    # ── Computer Networks ───────────────────────────────────────────────
    {
        "id": "cn_1",
        "skill": "Computer Networks",
        "question": "In the OSI model, at which layer does routing of data packets occur?",
        "options": ["Network Layer (Layer 3)", "Data Link Layer (Layer 2)", "Transport Layer (Layer 4)", "Session Layer (Layer 5)"],
        "correct_answer": "Network Layer (Layer 3)",
        "difficulty": "easy",
    },
    {
        "id": "cn_2",
        "skill": "Computer Networks",
        "question": "Which protocol resolves an IP address to a physical MAC address on a local network?",
        "options": ["ARP (Address Resolution Protocol)", "DHCP", "DNS", "ICMP"],
        "correct_answer": "ARP (Address Resolution Protocol)",
        "difficulty": "easy",
    },
    {
        "id": "cn_3",
        "skill": "Computer Networks",
        "question": "What is the standard subnet mask for a /24 IPv4 network prefix?",
        "options": ["255.255.255.0", "255.255.0.0", "255.255.255.128", "255.0.0.0"],
        "correct_answer": "255.255.255.0",
        "difficulty": "easy",
    },

    # ── TCP/IP ──────────────────────────────────────────────────────────
    {
        "id": "tcp_1",
        "skill": "TCP/IP",
        "question": "What is the sequence of packets exchanged in the TCP three-way handshake?",
        "options": ["SYN -> SYN-ACK -> ACK", "ACK -> SYN -> ACK", "SYN -> ACK -> DATA", "HELLO -> ACK -> CONNECT"],
        "correct_answer": "SYN -> SYN-ACK -> ACK",
        "difficulty": "easy",
    },
    {
        "id": "tcp_2",
        "skill": "TCP/IP",
        "question": "Which mechanism does TCP use to avoid sending more data than the receiver buffer can hold?",
        "options": ["Flow Control (Sliding Window)", "Congestion Collapse", "Slow Start Threshold", "Checksum Verification"],
        "correct_answer": "Flow Control (Sliding Window)",
        "difficulty": "medium",
    },
    {
        "id": "tcp_3",
        "skill": "TCP/IP",
        "question": "Which transport protocol is connectionless and does NOT guarantee packet delivery or order?",
        "options": ["UDP", "TCP", "SCTP", "TLS"],
        "correct_answer": "UDP",
        "difficulty": "easy",
    },

    # ── Linux ───────────────────────────────────────────────────────────
    {
        "id": "linux_1",
        "skill": "Linux",
        "question": "Which command is used to display currently running processes and system resource usage dynamically?",
        "options": ["top", "ps", "uptime", "free"],
        "correct_answer": "top",
        "difficulty": "easy",
    },
    {
        "id": "linux_2",
        "skill": "Linux",
        "question": "What does the permission 'chmod 755 filename' grant to the file owner, group, and others?",
        "options": [
            "Owner: rwx, Group: r-x, Others: r-x",
            "Owner: rwx, Group: rwx, Others: rwx",
            "Owner: rw-, Group: r--, Others: r--",
            "Owner: r-x, Group: r-x, Others: ---"
        ],
        "correct_answer": "Owner: rwx, Group: r-x, Others: r-x",
        "difficulty": "medium",
    },
    {
        "id": "linux_3",
        "skill": "Linux",
        "question": "Which Linux signal code is sent by default when executing 'kill <pid>'?",
        "options": ["SIGTERM (15)", "SIGKILL (9)", "SIGINT (2)", "SIGHUP (1)"],
        "correct_answer": "SIGTERM (15)",
        "difficulty": "medium",
    },

    # ── Machine Learning ────────────────────────────────────────────────
    {
        "id": "ml_1",
        "skill": "Machine Learning",
        "question": "When a model performs exceptionally well on training data but poorly on unseen test data, it is suffering from:",
        "options": ["Overfitting", "Underfitting", "Data Drift", "High Bias"],
        "correct_answer": "Overfitting",
        "difficulty": "easy",
    },
    {
        "id": "ml_2",
        "skill": "Machine Learning",
        "question": "Random Forest is an ensemble learning method primarily based on which technique?",
        "options": ["Bagging (Bootstrap Aggregating)", "Boosting", "Stacking", "Gradient Descent"],
        "correct_answer": "Bagging (Bootstrap Aggregating)",
        "difficulty": "easy",
    },
    {
        "id": "ml_3",
        "skill": "Machine Learning",
        "question": "Which evaluation metric is the harmonic mean of Precision and Recall?",
        "options": ["F1-Score", "ROC-AUC", "Accuracy", "Mean Absolute Error"],
        "correct_answer": "F1-Score",
        "difficulty": "easy",
    },

    # ── Statistics ──────────────────────────────────────────────────────
    {
        "id": "stats_1",
        "skill": "Statistics",
        "question": "What does the Central Limit Theorem state about the distribution of sample means from any population with finite variance?",
        "options": [
            "It approaches a normal distribution as sample size increases",
            "It becomes strictly uniform",
            "It always matches the population distribution exactly",
            "The sample variance approaches infinity"
        ],
        "correct_answer": "It approaches a normal distribution as sample size increases",
        "difficulty": "medium",
    },
    {
        "id": "stats_2",
        "skill": "Statistics",
        "question": "In hypothesis testing, rejecting a true null hypothesis is known as a:",
        "options": ["Type I Error (False Positive)", "Type II Error (False Negative)", "Sampling Bias", "Standard Error"],
        "correct_answer": "Type I Error (False Positive)",
        "difficulty": "medium",
    },
    {
        "id": "stats_3",
        "skill": "Statistics",
        "question": "Which measure of central tendency is least sensitive to extreme outliers in a dataset?",
        "options": ["Median", "Mean", "Standard Deviation", "Variance"],
        "correct_answer": "Median",
        "difficulty": "easy",
    },
]

# Quick lookup map by skill (case-insensitive)
SKILL_TO_QUESTIONS: dict[str, list[dict[str, Any]]] = {}
for q in QUESTION_BANK:
    key = q["skill"].strip().lower()
    SKILL_TO_QUESTIONS.setdefault(key, []).append(q)

QUESTION_BY_ID: dict[str, dict[str, Any]] = {q["id"]: q for q in QUESTION_BANK}

