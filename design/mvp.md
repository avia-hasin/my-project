# Tal-Bot: MVP

## Pain
Students at the academic center struggle daily to retrieve up-to-date and reliable information from the student regulations and institutional policies. The information is scattered and inaccessible across different secretariats (students, exams, dean, Midrasha, etc.) and email announcements.

## Product
A smart assistant with a user interface where a student can type questions in natural language about their personal status and rights (e.g., remaining Midrasha courses after marriage, room locations, or marriage entitlements) and receive an accurate, personalized answer that saves time and bureaucracy.

## Feature to AI Technique Mapping

| Feature | Technique |
| :--- | :--- |
| Uploading and indexing regulations, Midrasha rules, special population rights, and opening hours into a vector database to retrieve relevant clauses for the user's question. | RAG |
| Managing a continuous natural language conversation with the user until a clear, focused answer is reached. | LLM, Multi-turn conversation |
| Checking data from the student's question against the regulations and databases. | Tool calling, Ordinary code |
| Deciding at each step whether to answer the student, refer them to a human contact, or ask a clarifying question. | Agent |
