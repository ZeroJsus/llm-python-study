# LlamaIndex RAG Notes

LlamaIndex can be used to build RAG applications.
It helps load documents, split documents into chunks, build vector indexes,
retrieve relevant context, and connect the retrieved context to an LLM.

Typical use cases include enterprise knowledge base Q&A, customer support
assistants, document search, internal policy assistants, and personal note Q&A.

A production RAG system should use a real embedding model, persist indexes,
track document updates, handle permissions, and expose an API or UI.
