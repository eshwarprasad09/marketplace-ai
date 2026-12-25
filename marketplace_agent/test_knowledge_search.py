from marketplace_agent.knowledge_search import marketplace_knowlege

# Ask a question about the Qdrant documentation.
query = "How does Qdrant perform vector similarity search?"

# Retrieve relevant document chunks.
response = marketplace_knowlege(query)

# Print the results.
print("Query:", response["query"])
print("Total results:", response["total_results"])

# Display each retrieved document.
for index, result in enumerate(response["results"], start=1):

    print(f"\n--- Result {index} ---")
    print("Score:", result["score"])
    print("Title:", result["title"])
    print("Section:", result["section"])
    print("URL:", result["url"])
    print("Text:", result["text"])
