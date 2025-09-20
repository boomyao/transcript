"""
YouTube Transcription Demo

This script demonstrates how to use the new YouTube transcription features.
"""

import requests
import json
import time
from typing import Dict, Any

class YouTubeTranscriptionDemo:
    """Demo class for YouTube transcription features."""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        """
        Initialize demo client.
        
        Args:
            base_url: Base URL of the transcription service
        """
        self.base_url = base_url.rstrip('/')
    
    def transcribe_youtube_url(self, youtube_url: str) -> Dict[str, Any]:
        """
        Transcribe a YouTube video.
        
        Args:
            youtube_url: YouTube video URL
            
        Returns:
            API response dictionary
        """
        print(f"🎥 Transcribing YouTube video: {youtube_url}")
        
        response = requests.post(
            f"{self.base_url}/transcribe/youtube",
            json={"url": youtube_url},
            headers={"Content-Type": "application/json"}
        )
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Transcription successful!")
            print(f"   Video ID: {result['video_id']}")
            print(f"   Record ID: {result['record_id']}")
            print(f"   Cached: {result['cached']}")
            return result
        else:
            print(f"❌ Transcription failed: {response.status_code}")
            print(f"   Error: {response.text}")
            return {}
    
    def get_transcription_by_video_id(self, video_id: str) -> Dict[str, Any]:
        """
        Get transcription by video ID.
        
        Args:
            video_id: YouTube video ID
            
        Returns:
            API response dictionary
        """
        print(f"📖 Getting transcription for video ID: {video_id}")
        
        response = requests.get(f"{self.base_url}/transcription/{video_id}")
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Transcription found!")
            print(f"   Record ID: {result['record_id']}")
            print(f"   Created: {result['created_at']}")
            return result
        elif response.status_code == 404:
            print(f"❌ Transcription not found for video ID: {video_id}")
            return {}
        else:
            print(f"❌ Request failed: {response.status_code}")
            print(f"   Error: {response.text}")
            return {}
    
    def list_transcriptions(self, limit: int = 10) -> Dict[str, Any]:
        """
        List all transcriptions.
        
        Args:
            limit: Maximum number of results to return
            
        Returns:
            API response dictionary
        """
        print(f"📋 Listing transcriptions (limit: {limit})")
        
        response = requests.get(f"{self.base_url}/transcriptions?limit={limit}")
        
        if response.status_code == 200:
            result = response.json()
            transcriptions = result['transcriptions']
            print(f"✅ Found {len(transcriptions)} transcriptions")
            
            for i, trans in enumerate(transcriptions, 1):
                print(f"   {i}. Video ID: {trans['vid']}")
                print(f"      Language: {trans['language']}")
                print(f"      Duration: {trans['total_duration']}s")
                print(f"      Sentences: {trans['sentence_count']}")
                print(f"      Created: {trans['created_at']}")
                print()
            
            return result
        else:
            print(f"❌ Request failed: {response.status_code}")
            print(f"   Error: {response.text}")
            return {}
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get database statistics.
        
        Returns:
            API response dictionary
        """
        print("📊 Getting database statistics")
        
        response = requests.get(f"{self.base_url}/stats")
        
        if response.status_code == 200:
            result = response.json()
            stats = result['stats']
            print(f"✅ Database Statistics:")
            print(f"   Total transcriptions: {stats['total_transcriptions']}")
            print(f"   Recent activity (7 days): {stats['recent_activity']}")
            print(f"   Languages:")
            for lang_info in stats['languages']:
                print(f"     - {lang_info['language']}: {lang_info['count']}")
            print()
            return result
        else:
            print(f"❌ Request failed: {response.status_code}")
            print(f"   Error: {response.text}")
            return {}
    
    def health_check(self) -> bool:
        """
        Check if the service is healthy.
        
        Returns:
            True if healthy, False otherwise
        """
        try:
            response = requests.get(f"{self.base_url}/health", timeout=5)
            if response.status_code == 200:
                print("✅ Service is healthy")
                return True
            else:
                print(f"❌ Service health check failed: {response.status_code}")
                return False
        except Exception as e:
            print(f"❌ Cannot connect to service: {e}")
            return False

def demo_youtube_transcription():
    """Run a complete demonstration of YouTube transcription features."""
    print("🚀 YouTube Transcription Service Demo")
    print("=" * 50)
    
    # Initialize demo client
    demo = YouTubeTranscriptionDemo()
    
    # Check service health
    if not demo.health_check():
        print("❌ Service is not running. Please start the web service first:")
        print("   python web_app.py")
        return
    
    print()
    
    # Example YouTube URLs for demonstration
    example_urls = [
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",  # Rick Roll (short video)
        "https://youtu.be/dQw4w9WgXcQ",  # Alternative format
    ]
    
    print("📋 Available demo options:")
    print("1. Transcribe a YouTube video")
    print("2. Get transcription by video ID")
    print("3. List all transcriptions")
    print("4. Get database statistics")
    print("5. Run complete demo")
    print()
    
    choice = input("Choose an option (1-5): ").strip()
    
    if choice == "1":
        url = input("Enter YouTube URL: ").strip()
        if url:
            result = demo.transcribe_youtube_url(url)
            if result:
                print("\n📝 Transcription Preview:")
                transcription = result['transcription']
                print(f"Title: {transcription.get('video_metadata', {}).get('title', 'N/A')}")
                print(f"Language: {transcription['language']}")
                print(f"Duration: {transcription['total_duration']}s")
                print(f"Sentences: {len(transcription['sentences'])}")
                
                # Show first few sentences
                for i, sentence in enumerate(transcription['sentences'][:3], 1):
                    print(f"  {i}. [{sentence['start']:.1f}s-{sentence['end']:.1f}s] {sentence['text']}")
    
    elif choice == "2":
        video_id = input("Enter YouTube video ID: ").strip()
        if video_id:
            result = demo.get_transcription_by_video_id(video_id)
    
    elif choice == "3":
        limit = input("Enter limit (default 10): ").strip()
        limit = int(limit) if limit.isdigit() else 10
        demo.list_transcriptions(limit)
    
    elif choice == "4":
        demo.get_stats()
    
    elif choice == "5":
        print("🔄 Running complete demo...")
        print()
        
        # Get stats
        demo.get_stats()
        
        # List existing transcriptions
        demo.list_transcriptions(5)
        
        # Ask user for YouTube URL
        print("🎥 Let's transcribe a YouTube video!")
        url = input("Enter a YouTube URL (or press Enter for example): ").strip()
        
        if not url:
            # Use a short example video
            url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
            print(f"Using example URL: {url}")
        
        # Transcribe the video
        result = demo.transcribe_youtube_url(url)
        
        if result:
            video_id = result['video_id']
            
            # Wait a moment
            time.sleep(1)
            
            # Retrieve the transcription
            print("\n🔍 Retrieving transcription...")
            retrieved = demo.get_transcription_by_video_id(video_id)
            
            if retrieved:
                print("\n📊 Final statistics:")
                demo.get_stats()
    
    else:
        print("❌ Invalid choice")

if __name__ == "__main__":
    demo_youtube_transcription()
