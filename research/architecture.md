# Architecture

The FastAPI process owns dataset state and training state. Long training jobs run in background threads while status and result endpoints expose progress. The Next.js frontend consumes the documented API using a configurable `NEXT_PUBLIC_API_BASE_URL`.

For production, a separate Python host is preferred for full classical and quantum training.
