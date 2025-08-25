"""
NativAI - Voice-First Multilingual Agent Platform
Main application entry point
"""

import asyncio
import logging
from fastapi import FastAPI, WebSocket, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
import uvicorn
from pathlib import Path

from src.api.routes import router
from src.core.config import settings
from src.core.logger import setup_logging

# Setup logging
setup_logging()
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="NativAI Platform",
    description="Voice-First Multilingual Agent Platform",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(router, prefix="/api/v1")

# Serve static files
static_path = Path("src/frontend/static")
if static_path.exists():
    app.mount("/static", StaticFiles(directory=str(static_path)), name="static")

@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the main frontend page"""
    html_file = Path("src/frontend/templates/index.html")
    if html_file.exists():
        return HTMLResponse(content=html_file.read_text(), status_code=200)
    return HTMLResponse(
        content="""
        <html>
            <head><title>NativAI Platform</title></head>
            <body>
                <h1>NativAI Voice-First Multilingual Agent Platform</h1>
                <p>Platform is running! Access the API at <a href="/docs">/docs</a></p>
            </body>
        </html>
        """,
        status_code=200
    )

@app.on_event("startup")
async def startup_event():
    """Initialize the platform on startup"""
    logger.info("Starting NativAI Platform...")
    
    # Create necessary directories
    directories = [
        "data/audio/input",
        "data/audio/output", 
        "data/models",
        "data/conversations",
        "logs"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
    
    logger.info("NativAI Platform started successfully!")

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    logger.info("Shutting down NativAI Platform...")

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        log_level="info"
    )
