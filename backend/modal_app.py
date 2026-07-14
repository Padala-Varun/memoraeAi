"""
Modal deployment for MemoraeAI backend.

Deploys the FastAPI app as a serverless ASGI endpoint on Modal.

Usage:
    modal deploy modal_app.py       # Permanent deployment
    modal serve modal_app.py        # Temporary dev deployment

Prerequisites:
    1. modal token new              # Authenticate with Modal
    2. Create the secret:
       modal secret create memorae-secrets \\
           MISTRAL_API_KEY=... \\
           MONGODB_URI=... \\
           MONGODB_DATABASE=memorae_ai \\
           NEO4J_URI=... \\
           NEO4J_USERNAME=... \\
           NEO4J_PASSWORD=... \\
           NEO4J_DATABASE=... \\
           QDRANT_URL=... \\
           QDRANT_API_KEY=... \\
           CORS_ORIGINS=https://memorae-ai.vercel.app,http://localhost:5173
"""

import modal

# Define the container image with all dependencies + local source code
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "fastapi==0.115.0",
        "uvicorn[standard]==0.30.0",
        "pydantic>=2.0,<3.0",
        "pydantic-settings>=2.0,<3.0",
        "pymongo[srv]==4.8.0",
        "motor==3.5.0",
        "qdrant-client==1.11.0",
        "neo4j==5.23.0",
        "langchain-core>=0.3.0,<0.4.0",
        "langchain-mistralai>=0.2.0,<0.3.0",
        "langgraph>=0.2.0,<0.3.0",
        "httpx>=0.27.0,<0.28.0",
        "python-dotenv>=1.0.0,<2.0.0",
    )
    .add_local_dir("app", remote_path="/root/app")
)

# Create the Modal app
app = modal.App(
    name="memorae-ai",
    image=image,
)


@app.function(
    secrets=[modal.Secret.from_name("memorae-secrets")],
    timeout=300,
    scaledown_window=120,
)
@modal.concurrent(max_inputs=10)
@modal.asgi_app()
def fastapi_app():
    """Serve the MemoraeAI FastAPI application."""
    import sys
    sys.path.insert(0, "/root")

    from app.main import create_app
    return create_app()
