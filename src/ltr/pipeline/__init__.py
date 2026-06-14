"""The processing pipeline: ingest -> transcribe -> diarize -> transcript ->
moments -> reframe -> captions -> copy -> render -> predict.

Each stage is a module with a small, typed entry point. The orchestrator wires
them into a job. See approach.md section 4.
"""
