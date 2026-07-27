# Example Q&A (real, captured output)

Backend: `RAG_BACKEND=local` (embedded Qdrant `:memory:`, TF-IDF embeddings, local fallback reranker -- no API keys, no network). Run yourself with `python main.py "<question>"`.

```

Q: How long do I have to request a refund?
A: Based on faq.md (p.1): Refunds for orders that arrive late, cold, or incorrect are processed
Sources:

faq.md
Page 1

safety_and_privacy.md
Page 1

courier_policy.md
Page 1

restaurant_onboarding.md
Page 1
```

```

Q: How do couriers get paid?
A: Based on courier_policy.md (p.1): Couriers must use an insulated delivery bag provided by Yalla Eats.
Sources:

courier_policy.md
Page 1

safety_and_privacy.md
Page 1

restaurant_onboarding.md
Page 1
```

```

Q: What is the capital of France?
A: I don't have information about that in the current knowledge base. Please rephrase, or this may need to be escalated to a human agent.
Sources: (none - out of scope)
```

