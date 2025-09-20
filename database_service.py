"""
Database Service Module

This module provides SQLite database functionality for storing YouTube transcription records.
"""

import sqlite3
import json
import uuid
import logging
from typing import Dict, Any, Optional, List
from pathlib import Path
from dataclasses import asdict
from contextlib import contextmanager

from transcription_service import TranscriptionResult

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DatabaseService:
    """Database service for managing transcription records."""
    
    def __init__(self, db_path: str = "transcriptions.db"):
        """
        Initialize the database service.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._create_tables()
        logger.info(f"Database service initialized with path: {self.db_path}")
    
    def _create_tables(self):
        """Create database tables if they don't exist."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # Create transcriptions table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS transcriptions (
                    id TEXT PRIMARY KEY,
                    vid TEXT UNIQUE NOT NULL,
                    transcribe_result TEXT NOT NULL,
                    sentences TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Create index on vid for faster lookups
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_transcriptions_vid 
                ON transcriptions(vid)
            """)
            
            conn.commit()
            logger.info("✓ Database tables created/verified")
    
    @contextmanager
    def _get_connection(self):
        """Get database connection with automatic cleanup."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row  # Enable dict-like access
        try:
            yield conn
        finally:
            conn.close()
    
    def save_transcription(self, video_id: str, transcription_result: TranscriptionResult) -> str:
        """
        Save transcription result to database.
        
        Args:
            video_id: YouTube video ID
            transcription_result: TranscriptionResult object
            
        Returns:
            Record ID (UUID)
        """
        record_id = str(uuid.uuid4())
        # Serialize transcribe_result and sentences separately
        transcribe_result_json = json.dumps(transcription_result.transcribe_result, ensure_ascii=False)
        # Use to_dict() method to properly serialize SentenceChunk objects
        sentences_json = json.dumps([sentence.to_dict() for sentence in transcription_result.sentences], ensure_ascii=False)
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            try:
                cursor.execute("""
                    INSERT INTO transcriptions (id, vid, transcribe_result, sentences)
                    VALUES (?, ?, ?, ?)
                """, (record_id, video_id, transcribe_result_json, sentences_json))
                
                conn.commit()
                logger.info(f"✓ Transcription saved to database: {record_id} (video: {video_id})")
                return record_id
                
            except sqlite3.IntegrityError:
                # Video ID already exists, update the existing record
                cursor.execute("""
                    UPDATE transcriptions 
                    SET transcribe_result = ?, sentences = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE vid = ?
                """, (transcribe_result_json, sentences_json, video_id))
                
                # Get the existing record ID
                cursor.execute("SELECT id FROM transcriptions WHERE vid = ?", (video_id,))
                result = cursor.fetchone()
                existing_id = result['id'] if result else record_id
                
                conn.commit()
                logger.info(f"✓ Transcription updated in database: {existing_id} (video: {video_id})")
                return existing_id
    
    def get_transcription_by_video_id(self, video_id: str) -> Optional[Dict[str, Any]]:
        """
        Get transcription by YouTube video ID.
        
        Args:
            video_id: YouTube video ID
            
        Returns:
            Dictionary with transcription data or None if not found
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT id, vid, transcribe_result, sentences, created_at, updated_at
                FROM transcriptions
                WHERE vid = ?
            """, (video_id,))
            
            result = cursor.fetchone()
            
            if result:
                return {
                    'id': result['id'],
                    'vid': result['vid'],
                    'transcribe_result': json.loads(result['transcribe_result']),
                    'sentences': json.loads(result['sentences']),
                    'created_at': result['created_at'],
                    'updated_at': result['updated_at']
                }
            
            return None
    
    def get_transcription_by_id(self, record_id: str) -> Optional[Dict[str, Any]]:
        """
        Get transcription by record ID.
        
        Args:
            record_id: Record UUID
            
        Returns:
            Dictionary with transcription data or None if not found
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT id, vid, transcribe_result, sentences, created_at, updated_at
                FROM transcriptions
                WHERE id = ?
            """, (record_id,))
            
            result = cursor.fetchone()
            
            if result:
                return {
                    'id': result['id'],
                    'vid': result['vid'],
                    'transcribe_result': json.loads(result['transcribe_result']),
                    'sentences': json.loads(result['sentences']),
                    'created_at': result['created_at'],
                    'updated_at': result['updated_at']
                }
            
            return None
    
    def list_transcriptions(self, limit: int = 50, offset: int = 0) -> List[Dict[str, Any]]:
        """
        List all transcriptions with pagination.
        
        Args:
            limit: Maximum number of records to return
            offset: Number of records to skip
            
        Returns:
            List of transcription records
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT id, vid, created_at, updated_at,
                       json_extract(transcribe_result, '$.text') as full_text,
                       json_extract(transcribe_result, '$.language') as language,
                       json_extract(transcribe_result, '$.segments[-1].end') as total_duration,
                       json_array_length(sentences) as sentence_count
                FROM transcriptions
                ORDER BY created_at DESC
                LIMIT ? OFFSET ?
            """, (limit, offset))
            
            results = cursor.fetchall()
            
            return [{
                'id': row['id'],
                'vid': row['vid'],
                'transcribe_result': row['transcribe_result'],
                'sentences': row['sentences'],
                'language': row['language'],
                'total_duration': row['total_duration'],
                'sentence_count': row['sentence_count'],
                'created_at': row['created_at'],
                'updated_at': row['updated_at']
            } for row in results]
    
    def delete_transcription(self, video_id: str) -> bool:
        """
        Delete transcription by video ID.
        
        Args:
            video_id: YouTube video ID
            
        Returns:
            True if deleted, False if not found
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute("DELETE FROM transcriptions WHERE vid = ?", (video_id,))
            conn.commit()
            
            deleted = cursor.rowcount > 0
            if deleted:
                logger.info(f"✓ Transcription deleted: {video_id}")
            else:
                logger.warning(f"Transcription not found for deletion: {video_id}")
            
            return deleted

    def update_transcription(self, video_id: str, data: Dict[str, Any]) -> bool:
        """
        Update transcription by video ID.
        
        Args:
            video_id: YouTube video ID
            data: Dictionary with data to update
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            keys = data.keys()
            values = list(data.values())
            cursor.execute(f"UPDATE transcriptions SET {', '.join([f'{key} = ?' for key in keys])} WHERE vid = ?", values + [video_id])
            conn.commit()
            logger.info(f"✓ Transcription updated: {video_id}")
            return cursor.rowcount > 0
    
    def get_database_stats(self) -> Dict[str, Any]:
        """
        Get database statistics.
        
        Returns:
            Dictionary with database statistics
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # Total records
            cursor.execute("SELECT COUNT(*) as total FROM transcriptions")
            total = cursor.fetchone()['total']
            
            # Languages distribution
            cursor.execute("""
                SELECT json_extract(transcribe_result, '$.language') as language, COUNT(*) as count
                FROM transcriptions
                GROUP BY language
                ORDER BY count DESC
            """)
            languages = [{'language': row['language'], 'count': row['count']} 
                        for row in cursor.fetchall()]
            
            # Recent activity (last 7 days)
            cursor.execute("""
                SELECT COUNT(*) as recent_count
                FROM transcriptions
                WHERE created_at >= datetime('now', '-7 days')
            """)
            recent_count = cursor.fetchone()['recent_count']
            
            return {
                'total_transcriptions': total,
                'languages': languages,
                'recent_activity': recent_count,
                'database_path': str(self.db_path)
            }

# Convenience functions
def get_database_service() -> DatabaseService:
    """Get a database service instance."""
    return DatabaseService()

def save_youtube_transcription(video_id: str, transcription_result: TranscriptionResult) -> str:
    """
    Convenience function to save YouTube transcription.
    
    Args:
        video_id: YouTube video ID
        transcription_result: TranscriptionResult object
        
    Returns:
        Record ID
    """
    db_service = get_database_service()
    return db_service.save_transcription(video_id, transcription_result)

def get_youtube_transcription(video_id: str) -> Optional[Dict[str, Any]]:
    """
    Convenience function to get YouTube transcription.
    
    Args:
        video_id: YouTube video ID
        
    Returns:
        Transcription data or None
    """
    db_service = get_database_service()
    return db_service.get_transcription_by_video_id(video_id)
