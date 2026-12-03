
import asyncio
import threading
import uuid

from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.openapi.utils import get_openapi
from pydantic import BaseModel, Field

from src.retrieval import RetrievalEngine
from src.llm import answer_question
from src.indexing import index_new_documents


# ----------------------------------
# Configuration
# ----------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DOCUMENT_DIR = BASE_DIR / "data" / "documents"

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}

MAX_FILE_SIZE = 20 * 1024 * 1024

DOCUMENT_DIR.mkdir(parents=True, exist_ok=True)

INDEXING_LOCK = threading.Lock()


# ----------------------------------
# Indexing helper
# ----------------------------------

def index_and_refresh(engine):

    with INDEXING_LOCK:

        indexing_result = index_new_documents()

        engine.reload()

    return indexing_result


# ----------------------------------
# Application startup
# ----------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Loading RAG retrieval engine...")

    try:

        app.state.engine = RetrievalEngine()

        print("RAG engine loaded successfully.")

    except Exception as error:

        print(f"Failed to load RAG engine: {error}")

        raise

    yield

    print("API shutting down...")


app = FastAPI(
    title="Enterprise RAG Assistant API",
    description="An API for asking questions about company documents.",
    version="1.1.0",
    lifespan=lifespan
)


# ----------------------------------
# Chat request model
# ----------------------------------

class ChatRequest(BaseModel):

    question: str = Field(
        ...,
        min_length=1,
        description="Question about company documents"
    )


# ----------------------------------
# Health endpoint
# ----------------------------------

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "application": "Enterprise RAG Assistant API"
    }


# ----------------------------------
# Document upload endpoint
# ----------------------------------

@app.post("/upload")
async def upload_documents(
    files: list[UploadFile] = File(...)
):

    if not files:

        raise HTTPException(
            status_code=400,
            detail="Please upload at least one document."
        )

    uploaded_files = []
    failed_files = []

    for file in files:

        original_name = Path(file.filename or "").name

        extension = Path(original_name).suffix.lower()

        if not original_name:

            failed_files.append({
                "filename": "Unknown",
                "error": "Invalid filename."
            })

            await file.close()
            continue

        if extension not in ALLOWED_EXTENSIONS:

            failed_files.append({
                "filename": original_name,
                "error": "Unsupported file type. Allowed: PDF, DOCX, TXT."
            })

            await file.close()
            continue

        try:

            content = await file.read(MAX_FILE_SIZE + 1)

            if not content:

                failed_files.append({
                    "filename": original_name,
                    "error": "File is empty."
                })

                continue

            if len(content) > MAX_FILE_SIZE:

                failed_files.append({
                    "filename": original_name,
                    "error": "File exceeds the 20 MB limit."
                })

                continue

            stored_name = f"{uuid.uuid4().hex}{extension}"

            destination = DOCUMENT_DIR / stored_name

            destination.write_bytes(content)

            uploaded_files.append({
                "original_filename": original_name,
                "stored_filename": stored_name,
                "size_bytes": len(content),
                "status": "uploaded"
            })

        except OSError:

            failed_files.append({
                "filename": original_name,
                "error": "Unable to save the file."
            })

        finally:

            await file.close()

    # ----------------------------------
    # Automatic indexing
    # ----------------------------------

    indexing_result = None
    indexing_error = None

    if uploaded_files:

        try:

            indexing_result = await asyncio.to_thread(
                index_and_refresh,
                app.state.engine
            )

            for item in uploaded_files:
                item["status"] = "uploaded_and_indexed"

        except Exception as error:

            indexing_error = str(error)

            for item in uploaded_files:
                item["status"] = "uploaded_but_indexing_failed"

            print(f"Automatic indexing failed: {error}")

    if uploaded_files and indexing_error:

        message = (
            "Files were uploaded, but automatic indexing failed."
        )

    elif uploaded_files:

        message = (
            "Upload and automatic indexing completed."
        )

    else:

        message = "No files were uploaded successfully."

    return {

        "message": message,

        "uploaded_count": len(uploaded_files),

        "failed_count": len(failed_files),

        "uploaded_files": uploaded_files,

        "failed_files": failed_files,

        "indexing": {

            "status": (
                "failed" if indexing_error
                else "completed" if indexing_result is not None
                else "not_run"
            ),

            "error": indexing_error,

            "result": indexing_result
        }
    }


# ----------------------------------
# Chat endpoint
# ----------------------------------

@app.post("/chat")
def chat(request: ChatRequest):

    question = request.question.strip()

    if not question:

        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    try:

        engine = app.state.engine

        result = answer_question(
            question=question,
            engine=engine
        )

        return {

            "question": question,

            "answer": result.get("answer"),

            "sources": result.get("sources", []),

            "status": result.get("status", "unknown")
        }

    except Exception as error:

        print(f"Chat endpoint error: {error}")

        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing your question."
        )


# ----------------------------------
# Swagger OpenAPI compatibility
# ----------------------------------

def custom_openapi():

    if app.openapi_schema:
        return app.openapi_schema

    schema = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes,
    )

    # Convert the schema to OpenAPI 3.0
    schema["openapi"] = "3.0.3"

    components = schema.get(
        "components", {}
    ).get(
        "schemas", {}
    )

    for component in components.values():

        properties = component.get("properties", {})

        for prop in properties.values():

            if prop.get("type") == "array":

                items = prop.get("items", {})

                if items.get("contentMediaType"):

                    items.pop("contentMediaType", None)

                    items["format"] = "binary"

            elif prop.get("contentMediaType"):

                prop.pop("contentMediaType", None)

                prop["format"] = "binary"

    app.openapi_schema = schema

    return app.openapi_schema


app.openapi = custom_openapi
