import json
from main import ask_query

queries = ["What is the delivery fee for an order below INR 149?", "What is the capital of India?"]
with open("example_calls.txt", "w", encoding="utf-8") as f:
    for query in queries:
        response = {"query": query, "response": ask_query(query).model_dump()}
        f.write(json.dumps(response, indent=2))
        f.write("\n\n")
        print(json.dumps(response, indent=2))
