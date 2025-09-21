"""
Web Interface for Transcription Service

FastAPI-based web application for easy audio transcription with file upload support.
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, Request, Form
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import uvicorn
import tempfile
import shutil
from pathlib import Path
import json
import logging
from typing import List, Optional
import aiofiles
import os
import time

from transcription_service import TranscriptionService
from database_service import DatabaseService
from youtube_service import YouTubeTranscriptionService

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# FastAPI app will be created later with lifespan

# Global services
transcription_service = None
database_service = None
youtube_transcription_service = None

# Create directories
UPLOAD_DIR = Path("uploads")
OUTPUT_DIR = Path("output")
TEMP_DIR = Path("temp")

for directory in [UPLOAD_DIR, OUTPUT_DIR, TEMP_DIR]:
    directory.mkdir(exist_ok=True)

# Templates
templates = Jinja2Templates(directory="templates")

# Create templates directory and HTML template
def create_templates():
    """Create templates directory and HTML files."""
    templates_dir = Path("templates")
    templates_dir.mkdir(exist_ok=True)
    
    # Main HTML template
    html_content = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Audio Transcription Service</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        
        .container {
            max-width: 800px;
            margin: 0 auto;
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.1);
            overflow: hidden;
        }
        
        .header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 40px;
            text-align: center;
        }
        
        .header h1 {
            font-size: 2.5rem;
            margin-bottom: 10px;
        }
        
        .header p {
            font-size: 1.1rem;
            opacity: 0.9;
        }
        
        .content {
            padding: 40px;
        }
        
        .upload-section {
            border: 2px dashed #ddd;
            border-radius: 10px;
            padding: 40px;
            text-align: center;
            margin-bottom: 30px;
            transition: all 0.3s ease;
        }
        
        .upload-section:hover {
            border-color: #667eea;
            background: #f8f9ff;
        }
        
        .upload-section.dragover {
            border-color: #667eea;
            background: #f0f4ff;
            transform: scale(1.02);
        }
        
        .file-input {
            display: none;
        }
        
        .upload-btn {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 15px 30px;
            border-radius: 50px;
            font-size: 1.1rem;
            cursor: pointer;
            transition: all 0.3s ease;
            margin: 10px;
        }
        
        .upload-btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 20px rgba(102, 126, 234, 0.3);
        }
        
        .options {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }
        
        .option-group {
            background: #f8f9fa;
            padding: 20px;
            border-radius: 10px;
        }
        
        .option-group h3 {
            margin-bottom: 15px;
            color: #333;
        }
        
        select, input {
            width: 100%;
            padding: 10px;
            border: 1px solid #ddd;
            border-radius: 5px;
            font-size: 1rem;
        }
        
        .progress {
            display: none;
            margin: 20px 0;
        }
        
        .progress-bar {
            width: 100%;
            height: 20px;
            background: #f0f0f0;
            border-radius: 10px;
            overflow: hidden;
        }
        
        .progress-fill {
            height: 100%;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            width: 0%;
            transition: width 0.3s ease;
        }
        
        .results {
            display: none;
            margin-top: 30px;
            padding: 20px;
            background: #f8f9fa;
            border-radius: 10px;
        }
        
        .result-item {
            background: white;
            padding: 15px;
            margin: 10px 0;
            border-radius: 8px;
            border-left: 4px solid #667eea;
        }
        
        .sentence {
            margin: 10px 0;
            padding: 10px;
            background: #fff;
            border-radius: 5px;
            border-left: 3px solid #28a745;
        }
        
        .timestamp {
            color: #666;
            font-size: 0.9rem;
            margin-bottom: 5px;
        }
        
        .word-timing {
            display: inline-block;
            margin: 2px;
            padding: 2px 6px;
            background: #e9ecef;
            border-radius: 3px;
            font-size: 0.85rem;
            cursor: pointer;
            transition: background 0.2s ease;
        }
        
        .word-timing:hover {
            background: #667eea;
            color: white;
        }
        
        .download-links {
            margin-top: 20px;
            text-align: center;
        }
        
        .download-btn {
            display: inline-block;
            margin: 5px;
            padding: 10px 20px;
            background: #28a745;
            color: white;
            text-decoration: none;
            border-radius: 5px;
            transition: all 0.3s ease;
        }
        
        .download-btn:hover {
            background: #218838;
            transform: translateY(-1px);
        }
        
        .error {
            background: #f8d7da;
            color: #721c24;
            padding: 15px;
            border-radius: 5px;
            margin: 20px 0;
        }
        
        .success {
            background: #d4edda;
            color: #155724;
            padding: 15px;
            border-radius: 5px;
            margin: 20px 0;
        }
        
        @media (max-width: 600px) {
            .container {
                margin: 10px;
                border-radius: 10px;
            }
            
            .header {
                padding: 30px 20px;
            }
            
            .header h1 {
                font-size: 2rem;
            }
            
            .content {
                padding: 20px;
            }
            
            .options {
                grid-template-columns: 1fr;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🎙️ Audio Transcription</h1>
            <p>Transcribe audio with word-level timestamps for English learning</p>
        </div>
        
        <div class="content">
            <div class="upload-section" id="uploadSection">
                <h3>📁 Upload Audio File</h3>
                <p>Drag and drop your audio file here, or click to browse</p>
                <input type="file" id="audioFile" class="file-input" accept="audio/*,video/*">
                <button class="upload-btn" onclick="document.getElementById('audioFile').click()">
                    Choose File
                </button>
                <div id="fileName" style="margin-top: 10px; font-weight: bold;"></div>
            </div>
            
            <div class="options">
                <div class="option-group">
                    <h3>🤖 Model</h3>
                    <select id="model">
                        <option value="large-v3-turbo">Large V3 Turbo (Recommended)</option>
                        <option value="large-v3">Large V3</option>
                        <option value="large-v2">Large V2</option>
                        <option value="medium">Medium</option>
                        <option value="small">Small</option>
                        <option value="base">Base</option>
                        <option value="tiny">Tiny</option>
                    </select>
                </div>
                
                <div class="option-group">
                    <h3>📄 Output Format</h3>
                    <select id="format">
                        <option value="all">All Formats</option>
                        <option value="json">JSON Only</option>
                        <option value="txt">Text Only</option>
                        <option value="srt">SRT Only</option>
                    </select>
                </div>
            </div>
            
            <button class="upload-btn" onclick="transcribeAudio()" id="transcribeBtn" style="width: 100%; font-size: 1.2rem;">
                🚀 Start Transcription
            </button>
            
            <div class="progress" id="progress">
                <div class="progress-bar">
                    <div class="progress-fill" id="progressFill"></div>
                </div>
                <div id="progressText" style="text-align: center; margin-top: 10px;">Processing...</div>
            </div>
            
            <div class="results" id="results">
                <h3>📝 Transcription Results</h3>
                <div id="resultContent"></div>
                <div class="download-links" id="downloadLinks"></div>
            </div>
        </div>
    </div>
    
    <script>
        let uploadedFile = null;
        
        // File upload handling
        const uploadSection = document.getElementById('uploadSection');
        const fileInput = document.getElementById('audioFile');
        const fileName = document.getElementById('fileName');
        
        // Drag and drop
        uploadSection.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadSection.classList.add('dragover');
        });
        
        uploadSection.addEventListener('dragleave', () => {
            uploadSection.classList.remove('dragover');
        });
        
        uploadSection.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadSection.classList.remove('dragover');
            const files = e.dataTransfer.files;
            if (files.length > 0) {
                handleFileSelect(files[0]);
            }
        });
        
        fileInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                handleFileSelect(e.target.files[0]);
            }
        });
        
        function handleFileSelect(file) {
            uploadedFile = file;
            fileName.textContent = `Selected: ${file.name} (${(file.size / 1024 / 1024).toFixed(2)} MB)`;
            fileName.style.color = '#28a745';
        }
        
        async function transcribeAudio() {
            if (!uploadedFile) {
                alert('Please select an audio file first');
                return;
            }
            
            const transcribeBtn = document.getElementById('transcribeBtn');
            const progress = document.getElementById('progress');
            const results = document.getElementById('results');
            
            // Show progress
            transcribeBtn.disabled = true;
            transcribeBtn.textContent = '⏳ Processing...';
            progress.style.display = 'block';
            results.style.display = 'none';
            
            // Create form data
            const formData = new FormData();
            formData.append('file', uploadedFile);
            formData.append('model', document.getElementById('model').value);
            formData.append('format', document.getElementById('format').value);
            
            try {
                const response = await fetch('/transcribe', {
                    method: 'POST',
                    body: formData
                });
                
                if (!response.ok) {
                    throw new Error(`HTTP error! status: ${response.status}`);
                }
                
                const result = await response.json();
                displayResults(result);
                
            } catch (error) {
                console.error('Error:', error);
                document.getElementById('resultContent').innerHTML = 
                    `<div class="error">Error: ${error.message}</div>`;
                results.style.display = 'block';
            } finally {
                transcribeBtn.disabled = false;
                transcribeBtn.textContent = '🚀 Start Transcription';
                progress.style.display = 'none';
            }
        }
        
        function displayResults(data) {
            const resultContent = document.getElementById('resultContent');
            const downloadLinks = document.getElementById('downloadLinks');
            const results = document.getElementById('results');
            
            let html = `
                <div class="result-item">
                    <h4>📊 Summary</h4>
                    <p><strong>Language:</strong> ${data.language}</p>
                    <p><strong>Duration:</strong> ${data.total_duration.toFixed(2)}s</p>
                    <p><strong>Sentences:</strong> ${data.sentences.length}</p>
                    <p><strong>Total Words:</strong> ${data.metadata.total_words}</p>
                    <p><strong>Processing Time:</strong> ${data.processing_time.toFixed(2)}s</p>
                </div>
            `;
            
            html += '<div class="result-item"><h4>📝 Sentences with Timestamps</h4>';
            
            data.sentences.forEach((sentence, index) => {
                html += `
                    <div class="sentence">
                        <div class="timestamp">
                            [${sentence.start.toFixed(1)}s - ${sentence.end.toFixed(1)}s] 
                            Sentence ${index + 1} (${sentence.word_count} words)
                        </div>
                        <div style="margin: 10px 0; font-size: 1.1rem;">${sentence.text}</div>
                        <div style="margin-top: 10px;">
                            <strong>Word Timing:</strong><br>
                `;
                
                sentence.words.forEach(word => {
                    const confidence = word.confidence ? ` (${(word.confidence * 100).toFixed(0)}%)` : '';
                    html += `<span class="word-timing" title="[${word.start.toFixed(1)}s-${word.end.toFixed(1)}s]${confidence}">${word.word}</span>`;
                });
                
                html += '</div></div>';
            });
            
            html += '</div>';
            
            resultContent.innerHTML = html;
            
            // Download links
            if (data.download_links) {
                let downloadHtml = '<h4>📥 Download Results</h4>';
                Object.entries(data.download_links).forEach(([format, url]) => {
                    downloadHtml += `<a href="${url}" class="download-btn" download>${format.toUpperCase()}</a>`;
                });
                downloadLinks.innerHTML = downloadHtml;
            }
            
            results.style.display = 'block';
        }
    </script>
</body>
</html>'''
    
    with open(templates_dir / "index.html", "w", encoding="utf-8") as f:
        f.write(html_content)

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
        
        create_templates()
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

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    """Serve the main web interface."""
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/transcribe")
async def transcribe_audio(
    file: UploadFile = File(...),
    model: str = Form("large-v3-turbo"),
    format: str = Form("all")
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
        result = transcription_service.transcribe_audio(str(upload_path))
        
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
        youtube_url = body.get("url")
        
        if not youtube_url:
            raise HTTPException(status_code=400, detail="YouTube URL is required")
        
        # Validate YouTube URL
        if not youtube_transcription_service.youtube_service.is_valid_youtube_url(youtube_url):
            raise HTTPException(status_code=400, detail="Invalid YouTube URL")
        
        logger.info(f"Processing YouTube URL: {youtube_url}")
        
        # Transcribe YouTube video
        result = youtube_transcription_service.transcribe_youtube_url(youtube_url)
        
        return JSONResponse(content={
            "success": True,
            "video_id": result["video_id"],
            "record_id": result["record_id"],
            "cached": result.get("cached", False),
            "transcription": result["transcription"],
            "video_metadata": result.get("video_metadata", {}),
            "message": "Transcription completed successfully"
        })
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"YouTube transcription failed: {e}")
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")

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
