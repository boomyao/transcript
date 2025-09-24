"""
Web Interface for Transcription Service

FastAPI-based web application for easy audio transcription with file upload support.
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, Request, Form
from fastapi.responses import JSONResponse, FileResponse
import uvicorn
import shutil
from pathlib import Path
import logging
import time
import threading
import queue
import uuid
from datetime import datetime

from transcription_service import TranscriptionService
from database_service import DatabaseService
from youtube_service import YouTubeTranscriptionService

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global services
transcription_service = None
database_service = None
youtube_transcription_service = None

# In-memory task queue and state
task_queue = queue.Queue()
tasks = {}
task_lock = threading.Lock()
worker_thread = None

def _utc_now_iso():
    return datetime.utcnow().isoformat() + "Z"

def enqueue_youtube_task(video_id: str, divided_action: str = "llm") -> str:
    """Create a new task and enqueue it for background processing.

    If a task for the same video_id already exists (queued/running/completed),
    return its task_id instead of creating a duplicate.
    """
    with task_lock:
        for existing in tasks.values():
            if existing.get("video_id") == video_id and existing.get("status") in ("queued", "running", "completed"):
                return existing["task_id"]

        task_id = str(uuid.uuid4())
        task_data = {
            "task_id": task_id,
            "video_id": video_id,
            "divided_action": divided_action,
            "status": "queued",
            "created_at": _utc_now_iso(),
            "updated_at": _utc_now_iso(),
            "result": None,
            "error": None,
        }
        tasks[task_id] = task_data

    # Put a tuple with necessary info
    task_queue.put((task_id, video_id, divided_action))
    return task_id

def worker_loop():
    """Background worker that processes YouTube transcription tasks."""
    while True:
        task_id, video_id, divided_action = task_queue.get()
        try:
            with task_lock:
                if task_id in tasks:
                    tasks[task_id]["status"] = "running"
                    tasks[task_id]["updated_at"] = _utc_now_iso()
            # Process
            result = youtube_transcription_service.transcribe_youtube_url(
                f"https://www.youtube.com/watch?v={video_id}",
                cleanup=True,
                divided_action=divided_action,
            )
            with task_lock:
                if task_id in tasks:
                    tasks[task_id]["status"] = "completed"
                    tasks[task_id]["updated_at"] = _utc_now_iso()
                    tasks[task_id]["result"] = result
        except Exception as e:
            logger.error(f"Task {task_id} failed: {e}")
            with task_lock:
                if task_id in tasks:
                    tasks[task_id]["status"] = "failed"
                    tasks[task_id]["updated_at"] = _utc_now_iso()
                    tasks[task_id]["error"] = str(e)
        finally:
            task_queue.task_done()

# Create directories
UPLOAD_DIR = Path("uploads")
OUTPUT_DIR = Path("output")
TEMP_DIR = Path("temp")

for directory in [UPLOAD_DIR, OUTPUT_DIR, TEMP_DIR]:
    directory.mkdir(exist_ok=True)

# Initialize services and templates
from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    global transcription_service, database_service, youtube_transcription_service
    logger.info("Starting services...")
    
    try:
        # Initialize core services
        transcription_service = TranscriptionService()
        database_service = DatabaseService()
        youtube_transcription_service = YouTubeTranscriptionService(
            transcription_service, 
            database_service,
            str(TEMP_DIR)
        )
        # Start background worker thread
        global worker_thread
        if worker_thread is None or not worker_thread.is_alive():
            worker_thread = threading.Thread(target=worker_loop, daemon=True)
            worker_thread.start()
        
        logger.info("✓ All services ready")
        
        yield
        
    except Exception as e:
        logger.error(f"Failed to initialize services: {e}")
        raise
    finally:
        # Cleanup (if needed)
        logger.info("Shutting down services...")

# Update app creation to use lifespan
app = FastAPI(
    title="Audio Transcription Service",
    description="Transcribe audio files with word-level timestamps for English learning",
    version="1.0.0",
    lifespan=lifespan
)

@app.post("/transcribe")
async def transcribe_audio(
    file: UploadFile = File(...),
    model: str = Form("large-v3-turbo"),
    format: str = Form("all"),
    chunking: str = Form("spacy")
):
    """Transcribe uploaded audio file."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")
    
    # Check file type
    allowed_types = {
        'audio/mpeg', 'audio/mp3', 'audio/wav', 'audio/flac', 
        'audio/aac', 'audio/ogg', 'video/mp4', 'video/quicktime'
    }
    
    if file.content_type not in allowed_types and not any(
        file.filename.lower().endswith(ext) 
        for ext in ['.mp3', '.wav', '.flac', '.aac', '.ogg', '.m4a', '.mp4', '.mov']
    ):
        raise HTTPException(
            status_code=400, 
            detail="Unsupported file type. Please upload an audio or video file."
        )
    
    # Save uploaded file
    file_id = f"{int(time.time())}_{file.filename}"
    upload_path = UPLOAD_DIR / file_id
    
    try:
        with open(upload_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        logger.info(f"Processing uploaded file: {file.filename}")
        
        # Transcribe
        result = transcription_service.transcribe_audio(str(upload_path), chunking=chunking)
        
        # Save results in requested formats
        output_base = OUTPUT_DIR / Path(file.filename).stem
        download_links = {}
        
        if format == "all" or "json" in format:
            json_path = f"{output_base}.json"
            transcription_service.save_transcription(result, json_path, "json")
            download_links["json"] = f"/download/{Path(json_path).name}"
        
        if format == "all" or "txt" in format:
            txt_path = f"{output_base}.txt"
            transcription_service.save_transcription(result, txt_path, "txt")
            download_links["txt"] = f"/download/{Path(txt_path).name}"
        
        if format == "all" or "srt" in format:
            srt_path = f"{output_base}.srt"
            transcription_service.save_transcription(result, srt_path, "srt")
            download_links["srt"] = f"/download/{Path(srt_path).name}"
        
        # Prepare response
        response_data = result.to_dict()
        response_data["download_links"] = download_links
        
        return JSONResponse(content=response_data)
        
    except Exception as e:
        logger.error(f"Transcription failed: {e}")
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")
    
    finally:
        # Clean up uploaded file
        if upload_path.exists():
            upload_path.unlink()

@app.get("/download/{filename}")
async def download_file(filename: str):
    """Download transcription result files."""
    file_path = OUTPUT_DIR / filename
    
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    
    return FileResponse(
        path=str(file_path),
        filename=filename,
        media_type='application/octet-stream'
    )

@app.post("/transcribe/youtube")
async def transcribe_youtube(request: Request):
    """Transcribe YouTube video from URL."""
    try:
        body = await request.json()
        video_id = body.get("video_id")
        youtube_url = f"https://www.youtube.com/watch?v={video_id}"
        
        if not video_id:
            raise HTTPException(status_code=400, detail="Video ID is required")
        
        # Validate YouTube URL
        if not youtube_transcription_service.youtube_service.is_valid_youtube_url(youtube_url):
            raise HTTPException(status_code=400, detail="Invalid YouTube URL")
        
        logger.info(f"Processing YouTube URL: {youtube_url}")
        
        result = youtube_transcription_service.transcribe_youtube_url(youtube_url)
        
        return JSONResponse(content={
            "success": True,
            "data": result,
        })
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"YouTube transcription failed: {e}")
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")

@app.post("/transcribe/youtube/queue")
async def enqueue_transcribe_youtube(request: Request):
    """Enqueue a YouTube transcription task and return a task ID."""
    try:
        body = await request.json()
        video_id = body.get("video_id")
        divided_action = body.get("divided_action", "llm")
        if not video_id:
            raise HTTPException(status_code=400, detail="Video ID is required")

        # Check in-memory tasks for duplicates
        with task_lock:
            for t in tasks.values():
                if t.get("video_id") == video_id and t.get("status") in ("queued", "running", "completed"):
                    return JSONResponse(content={
                        "success": True,
                        "already_exists": True,
                        "source": "task",
                        "task_id": t["task_id"],
                        "status": t["status"],
                    })

        task_id = enqueue_youtube_task(video_id, divided_action)
        return JSONResponse(content={
            "success": True,
            "task_id": task_id,
            "status": "queued",
        })
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to enqueue task: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to enqueue task: {str(e)}")

@app.get("/transcribe/youtube/task/{task_id}")
async def get_transcribe_youtube_task_status(task_id: str):
    """Get the status of a background task."""
    with task_lock:
        task = tasks.get(task_id)
        if not task:
            raise HTTPException(status_code=404, detail="Task not found")
        # Do not return large payloads unless completed
        response = {
            "success": True,
            "task_id": task["task_id"],
            "status": task["status"],
            "video_id": task["video_id"],
            "divided_action": task["divided_action"],
            "created_at": task["created_at"],
            "updated_at": task["updated_at"],
        }
        if task["status"] == "failed":
            response["error"] = task["error"]
        if task["status"] == "completed":
            response["data"] = task["result"]
        return JSONResponse(content=response)

@app.get("/transcription/{video_id}")
async def get_transcription_by_video_id(video_id: str):
    """Get transcription by YouTube video ID."""
    try:
        result = database_service.get_transcription_by_video_id(video_id)
        
        if not result:
            raise HTTPException(status_code=404, detail=f"Transcription not found for video ID: {video_id}")
        
        return JSONResponse(content={
            "success": True,
            "data": result,
        })
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get transcription: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get transcription: {str(e)}")

@app.get("/transcriptions")
async def list_transcriptions(limit: int = 50, offset: int = 0):
    """List all transcriptions with pagination."""
    try:
        results = database_service.list_transcriptions(limit=limit, offset=offset)
        stats = database_service.get_database_stats()
        
        return JSONResponse(content={
            "success": True,
            "transcriptions": results,
            "pagination": {
                "limit": limit,
                "offset": offset,
                "total": stats["total_transcriptions"]
            },
            "stats": stats
        })
        
    except Exception as e:
        logger.error(f"Failed to list transcriptions: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to list transcriptions: {str(e)}")

@app.delete("/transcription/{video_id}")
async def delete_transcription(video_id: str):
    """Delete transcription by video ID."""
    try:
        deleted = database_service.delete_transcription(video_id)
        
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Transcription not found for video ID: {video_id}")
        
        return JSONResponse(content={
            "success": True,
            "message": f"Transcription deleted for video ID: {video_id}"
        })
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete transcription: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to delete transcription: {str(e)}")

@app.get("/stats")
async def get_database_stats():
    """Get database statistics."""
    try:
        stats = database_service.get_database_stats()
        return JSONResponse(content={"success": True, "stats": stats})
        
    except Exception as e:
        logger.error(f"Failed to get stats: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get stats: {str(e)}")

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "transcription"}

def main():
    """Main function to start the web service."""
    print("🚀 Starting Audio Transcription Web Service...")
    print("📍 Access the web interface at: http://localhost:8000")
    print("📊 API documentation at: http://localhost:8000/docs")
    
    uvicorn.run(
        "web_app:app",
        host="0.0.0.0",
        port=8010,
        reload=True
    )

if __name__ == "__main__":
    main()
