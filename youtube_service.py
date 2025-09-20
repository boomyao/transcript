"""
YouTube Service Module

This module provides YouTube video downloading functionality using yt-dlp
for extracting audio files and video metadata.
"""

import yt_dlp
import os
import re
import logging
import tempfile
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
from urllib.parse import urlparse, parse_qs

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class YouTubeService:
    """Service for downloading YouTube videos and extracting audio."""
    
    def __init__(self, download_dir: str = "temp"):
        """
        Initialize YouTube service.
        
        Args:
            download_dir: Directory to store downloaded audio files
        """
        self.download_dir = Path(download_dir)
        self.download_dir.mkdir(exist_ok=True)
        logger.info(f"YouTube service initialized with download dir: {self.download_dir}")
    
    def extract_video_id(self, url: str) -> str:
        """
        Extract YouTube video ID from URL.
        
        Args:
            url: YouTube video URL
            
        Returns:
            Video ID string
            
        Raises:
            ValueError: If URL is not a valid YouTube URL
        """
        # Common YouTube URL patterns
        patterns = [
            r'(?:youtube\.com\/watch\?v=|youtu\.be\/|youtube\.com\/embed\/)([a-zA-Z0-9_-]{11})',
            r'youtube\.com\/watch\?.*v=([a-zA-Z0-9_-]{11})',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, url)
            if match:
                video_id = match.group(1)
                logger.info(f"Extracted video ID: {video_id} from URL: {url}")
                return video_id
        
        raise ValueError(f"Invalid YouTube URL: {url}")
    
    def get_video_info(self, url: str) -> Dict[str, Any]:
        """
        Get video metadata without downloading.
        
        Args:
            url: YouTube video URL
            
        Returns:
            Dictionary with video metadata
        """
        ydl_opts = {
            'quiet': True,
            'no_warnings': True,
        }
        
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=False)
                
                metadata = {
                    'id': info.get('id'),
                    'title': info.get('title'),
                    'description': info.get('description'),
                    'duration': info.get('duration'),
                    'uploader': info.get('uploader'),
                    'upload_date': info.get('upload_date'),
                    'view_count': info.get('view_count'),
                    'like_count': info.get('like_count'),
                    'thumbnail': info.get('thumbnail'),
                    'webpage_url': info.get('webpage_url'),
                }
                
                logger.info(f"✓ Retrieved metadata for: {metadata.get('title', 'Unknown')}")
                return metadata
                
        except Exception as e:
            logger.error(f"Failed to get video info: {e}")
            raise
    
    def download_audio(self, url: str, output_format: str = 'mp3') -> Tuple[str, Dict[str, Any]]:
        """
        Download audio from YouTube video.
        
        Args:
            url: YouTube video URL
            output_format: Audio format (mp3, wav, m4a, etc.)
            
        Returns:
            Tuple of (audio_file_path, video_metadata)
        """
        video_id = self.extract_video_id(url)
        
        # Create unique filename
        output_filename = f"{video_id}.%(ext)s"
        output_path = self.download_dir / output_filename
        
        ydl_opts = {
            'format': 'bestaudio/best',
            'outtmpl': str(output_path),
            'postprocessors': [{
                'key': 'FFmpegExtractAudio',
                'preferredcodec': output_format,
                'preferredquality': '192',
            }],
            'quiet': False,
            'no_warnings': False,
        }
        
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                # Extract info and download
                logger.info(f"Starting download for video: {video_id}")
                info = ydl.extract_info(url, download=True)
                
                # Get the actual output file path
                audio_file = self.download_dir / f"{video_id}.{output_format}"
                
                if not audio_file.exists():
                    # Try to find the downloaded file with different extensions
                    for ext in ['mp3', 'wav', 'm4a', 'webm']:
                        potential_file = self.download_dir / f"{video_id}.{ext}"
                        if potential_file.exists():
                            audio_file = potential_file
                            break
                
                if not audio_file.exists():
                    raise FileNotFoundError(f"Downloaded audio file not found: {audio_file}")
                
                metadata = {
                    'id': info.get('id'),
                    'title': info.get('title'),
                    'description': info.get('description'),
                    'duration': info.get('duration'),
                    'uploader': info.get('uploader'),
                    'upload_date': info.get('upload_date'),
                    'view_count': info.get('view_count'),
                    'like_count': info.get('like_count'),
                    'thumbnail': info.get('thumbnail'),
                    'webpage_url': info.get('webpage_url'),
                    'audio_file': str(audio_file),
                    'file_size': audio_file.stat().st_size if audio_file.exists() else 0
                }
                
                logger.info(f"✓ Audio downloaded: {audio_file.name} ({metadata['file_size']/1024/1024:.1f} MB)")
                return str(audio_file), metadata
                
        except Exception as e:
            logger.error(f"Failed to download audio: {e}")
            raise
    
    def cleanup_audio_file(self, audio_file_path: str):
        """
        Clean up downloaded audio file.
        
        Args:
            audio_file_path: Path to audio file to delete
        """
        try:
            audio_file = Path(audio_file_path)
            if audio_file.exists():
                audio_file.unlink()
                logger.info(f"✓ Cleaned up audio file: {audio_file.name}")
        except Exception as e:
            logger.warning(f"Failed to cleanup audio file {audio_file_path}: {e}")
    
    def is_valid_youtube_url(self, url: str) -> bool:
        """
        Check if URL is a valid YouTube URL.
        
        Args:
            url: URL to validate
            
        Returns:
            True if valid YouTube URL, False otherwise
        """
        try:
            self.extract_video_id(url)
            return True
        except ValueError:
            return False
    
    def get_download_progress_hook(self, callback_func):
        """
        Create a progress hook for yt-dlp downloads.
        
        Args:
            callback_func: Function to call with progress updates
            
        Returns:
            Progress hook function
        """
        def progress_hook(d):
            if d['status'] == 'downloading':
                if 'total_bytes' in d:
                    percent = d.get('downloaded_bytes', 0) / d['total_bytes'] * 100
                    callback_func({
                        'status': 'downloading',
                        'percent': percent,
                        'downloaded_bytes': d.get('downloaded_bytes', 0),
                        'total_bytes': d['total_bytes'],
                        'speed': d.get('speed', 0),
                        'eta': d.get('eta', 0)
                    })
            elif d['status'] == 'finished':
                callback_func({
                    'status': 'finished',
                    'filename': d['filename']
                })
        
        return progress_hook

class YouTubeTranscriptionService:
    """Combined service for YouTube download and transcription."""
    
    def __init__(self, transcription_service, database_service, download_dir: str = "temp"):
        self.youtube_service = YouTubeService(download_dir)
        self.transcription_service = transcription_service
        self.database_service = database_service
        logger.info("YouTube transcription service initialized")
    
    def transcribe_youtube_url(self, url: str, cleanup: bool = True, divided_action: str = "spacy") -> Dict[str, Any]:
        """
        Download YouTube video, transcribe audio, and save to database.
        
        Args:
            url: YouTube video URL
            cleanup: Whether to delete downloaded audio file after transcription
            
        Returns:
            Dictionary with transcription result and metadata
        """
        try:
            # Extract video ID
            video_id = self.youtube_service.extract_video_id(url)
            
            # Check if already transcribed
            existing = self.database_service.get_transcription_by_video_id(video_id)
            if existing:
                logger.info(f"Transcription already exists for video: {video_id}")
                return {
                    'video_id': video_id,
                    'record_id': existing['id'],
                    'transcription': {
                        'transcribe_result': existing['transcribe_result'],
                        'sentences': existing['sentences']
                    },
                    'cached': True,
                    'created_at': existing['created_at'],
                    'updated_at': existing['updated_at']
                }
            
            # Download audio
            logger.info(f"Downloading audio for video: {video_id}")
            audio_file_path, video_metadata = self.youtube_service.download_audio(url)
            
            try:
                # Transcribe audio
                logger.info(f"Transcribing audio: {audio_file_path}")
                transcription_result = self.transcription_service.transcribe_audio(audio_file_path, use_spacy=divided_action == "spacy")
                
                # Add video metadata to transcription result
                transcription_dict = transcription_result.to_dict()
                transcription_dict['video_metadata'] = video_metadata
                
                # Save to database
                record_id = self.database_service.save_transcription(video_id, transcription_result)
                
                logger.info(f"✓ YouTube transcription completed: {video_id}")
                
                return {
                    'video_id': video_id,
                    'record_id': record_id,
                    'transcription': transcription_dict,
                    'video_metadata': video_metadata,
                    'cached': False
                }
                
            finally:
                # Cleanup downloaded file if requested
                if cleanup:
                    self.youtube_service.cleanup_audio_file(audio_file_path)
                    
        except Exception as e:
            logger.error(f"YouTube transcription failed: {e}")
            raise
    
    def get_transcription_by_video_id(self, video_id: str) -> Optional[Dict[str, Any]]:
        """
        Get transcription by video ID.
        
        Args:
            video_id: YouTube video ID
            
        Returns:
            Transcription data or None if not found
        """
        return self.database_service.get_transcription_by_video_id(video_id)

# Convenience functions
def download_youtube_audio(url: str, download_dir: str = "temp") -> Tuple[str, Dict[str, Any]]:
    """
    Convenience function to download YouTube audio.
    
    Args:
        url: YouTube video URL
        download_dir: Download directory
        
    Returns:
        Tuple of (audio_file_path, video_metadata)
    """
    service = YouTubeService(download_dir)
    return service.download_audio(url)

def extract_youtube_video_id(url: str) -> str:
    """
    Convenience function to extract video ID from YouTube URL.
    
    Args:
        url: YouTube video URL
        
    Returns:
        Video ID string
    """
    service = YouTubeService()
    return service.extract_video_id(url)

def is_youtube_url(url: str) -> bool:
    """
    Convenience function to check if URL is a valid YouTube URL.
    
    Args:
        url: URL to validate
        
    Returns:
        True if valid YouTube URL, False otherwise
    """
    service = YouTubeService()
    return service.is_valid_youtube_url(url)
