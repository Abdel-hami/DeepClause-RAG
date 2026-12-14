import logging
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from api.routers import query
from pipeline import RAGPipeline

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


@asynccontextmanager
async def lifespan(app):
    app.state.ragPipeline = RAGPipeline()
    yield
    app.state.ragPipeline.search.client.close()


def create_app():
    app = FastAPI(title="DeepClause — Contract Intelligence", version="1.1.0", lifespan=lifespan)
    app.include_router(query.router)

    @app.get("/health")
    def health():
        try:
            search = app.state.ragPipeline.search
            exists = search.client.collection_exists(search.collection_name)
            return JSONResponse({"status": "ready" if exists else "ingestion_required"}, status_code=200 if exists else 503)
        except Exception:
            return JSONResponse({"status": "database_unavailable"}, status_code=503)

    return app


app = create_app()
