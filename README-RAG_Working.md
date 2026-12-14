# How RAG works?

## 1. First, Nomic embeds your documents

- Suppose you have three documents:

> Doc 1: "Employees get 20 days of annual leave."

> Doc 2: "The company provides free lunch."

> Doc 3: "Employees work from 9 AM to 5 PM."

- You pass each document through nomic-embed-text:

> Doc 1 → [0.12, 0.43, ...] → 768 dimensions
> Doc 2 → [0.78, 0.21, ...] → 768 dimensions
> Doc 3 → [0.34, 0.67, ...] → 768 dimensions

- You store these vectors in a vector database, such as ChromaDB, along with their original text.

## 2. The user asks a question

> "How many vacation days do I get?"

- You pass this question through Nomic as well.

```
Question
   ↓
nomic-embed-text
   ↓
[0.11, 0.41, ...]  (768 dimensions)
```

## 3. You find the most relevant document

- Your vector database compares the question's embedding against the stored document embeddings.

- For example, suppose cosine similarity gives:

```
Document	Similarity
Doc 1	0.94
Doc 2	0.32
Doc 3	0.41
```

- Doc 1 is the closest match.

> "Employees get 20 days of annual leave."

## 4. NOW Bonsai comes into the picture!

- You construct a prompt containing the retrieved document and the user's question.
```
Context:
Employees get 20 days of annual leave.

Question:
How many vacation days do I get?

Instructions:
Answer the question using only the provided context.
```

- You send this prompt to bonsai-2:2b through Ollama.

- Bonsai reads the context and generates:

```
"You get 20 days of annual leave."
```

>[!IMPORTANT]
> - You never needed bonsai for the retrieval, we need it to answer more complex questions.
> - Say the user asks
> ```
> "Compare our vacation policy with our sick leave policy and explain the differences."
>```