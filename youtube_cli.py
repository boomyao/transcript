#!/usr/bin/env python3
"""
YouTube Transcription CLI

Command-line interface for YouTube transcription features.
"""

import argparse
import json
import sys
from pathlib import Path

# Add the current directory to Python path for imports
sys.path.insert(0, str(Path(__file__).parent))

from database_service import DatabaseService
from youtube_service import YouTubeTranscriptionService
from spliter import Spliter
from transcription_service import TranscriptionService

def re_divide_transcription(video_id: str):
    """Re-divide transcription by video ID."""
    print(f"📤 Re-dividing transcription for video ID: {video_id}")
    database_service = DatabaseService()
    result = database_service.get_transcription_by_video_id(video_id)
    if not result or not result['transcribe_result']:
        print(f"❌ Transcription not found for video ID: {video_id}")
        return False
    sentences = Spliter().create_semantic_chunks(result['transcribe_result'], use_spacy=False)
    sentences_json = json.dumps([sentence.to_dict() for sentence in sentences])
    database_service.update_transcription(video_id, {'sentences': sentences_json}) # json dump sentences
    print(f"✅ Transcription re-divided!")
    return True

def transcribe_youtube_url(url: str, cleanup: bool = True, divided_action: str = "spacy"):
    """Transcribe a YouTube URL and save to database."""
    print(f"🎥 Transcribing YouTube video: {url}")
    
    try:
        # Initialize services
        transcription_service = TranscriptionService()
        database_service = DatabaseService()
        youtube_service = YouTubeTranscriptionService(
            transcription_service, 
            database_service, 
            "temp"
        )
        
        # Transcribe
        result = youtube_service.transcribe_youtube_url(url, cleanup=cleanup, divided_action=divided_action)
        
        print(f"✅ Transcription completed!")
        print(f"   Video ID: {result['video_id']}")
        print(f"   Record ID: {result['record_id']}")
        print(f"   Cached: {result.get('cached', False)}")
        
        # Print summary
        transcription = result['transcription']
        print(f"\n📊 Summary:")
        print(f"   Title: {transcription.get('video_metadata', {}).get('title', 'N/A')}")
        print(f"   Language: {transcription['language']}")
        print(f"   Duration: {transcription['total_duration']:.2f}s")
        print(f"   Sentences: {len(transcription['sentences'])}")
        print(f"   Total Words: {transcription['metadata']['total_words']}")
        
        return result
        
    except Exception as e:
        print(f"❌ Transcription failed: {e}")
        return None

def transcribe_youtube_url(url: str, cleanup: bool = True, divided_action: bool = False):
    """Transcribe a YouTube URL and save to database."""
    print(f"🎥 Transcribing YouTube video: {url}")
    
    try:
        # Initialize services
        transcription_service = TranscriptionService()
        database_service = DatabaseService()
        youtube_service = YouTubeTranscriptionService(
            transcription_service, 
            database_service, 
            "temp"
        )
        
        # Transcribe
        result = youtube_service.transcribe_youtube_url(url, cleanup=cleanup, divided_action=divided_action)
        
        print(f"✅ Transcription completed!")
        print(f"   Video ID: {result['video_id']}")
        print(f"   Record ID: {result['record_id']}")
        print(f"   Cached: {result.get('cached', False)}")
        
        # Print summary
        transcription = result['transcription']
        print(f"\n📊 Summary:")
        print(f"   Title: {transcription.get('video_metadata', {}).get('title', 'N/A')}")
        print(f"   Language: {transcription['language']}")
        print(f"   Duration: {transcription['total_duration']:.2f}s")
        print(f"   Sentences: {len(transcription['sentences'])}")
        print(f"   Total Words: {transcription['metadata']['total_words']}")
        
        return result
        
    except Exception as e:
        print(f"❌ Transcription failed: {e}")
        return None

def get_transcription(video_id: str):
    """Get transcription by video ID."""
    print(f"📖 Getting transcription for video ID: {video_id}")
    
    try:
        database_service = DatabaseService()
        result = database_service.get_transcription_by_video_id(video_id)
        
        if result:
            print(f"✅ Transcription found!")
            print(f"   Record ID: {result['id']}")
            print(f"   Created: {result['created_at']}")
            
            # Print transcription details
            data = result['data']
            print(f"\n📊 Details:")
            print(f"   Language: {data['language']}")
            print(f"   Duration: {data['total_duration']:.2f}s")
            print(f"   Sentences: {len(data['sentences'])}")
            print(f"   Total Words: {data['metadata']['total_words']}")
            
            return result
        else:
            print(f"❌ Transcription not found for video ID: {video_id}")
            return None
            
    except Exception as e:
        print(f"❌ Failed to get transcription: {e}")
        return None

def list_transcriptions(limit: int = 10):
    """List all transcriptions."""
    print(f"📋 Listing transcriptions (limit: {limit})")
    
    try:
        database_service = DatabaseService()
        results = database_service.list_transcriptions(limit=limit)
        
        if results:
            print(f"✅ Found {len(results)} transcriptions:")
            print()
            
            for i, trans in enumerate(results, 1):
                print(f"   {i}. Video ID: {trans['vid']}")
                print(f"      Language: {trans['language']}")
                print(f"      Duration: {trans['total_duration']}s")
                print(f"      Sentences: {trans['sentence_count']}")
                print(f"      Created: {trans['created_at']}")
                print()
        else:
            print("📭 No transcriptions found")
            
        return results
        
    except Exception as e:
        print(f"❌ Failed to list transcriptions: {e}")
        return []

def show_stats():
    """Show database statistics."""
    print("📊 Database Statistics")
    
    try:
        database_service = DatabaseService()
        stats = database_service.get_database_stats()
        
        print(f"   Total transcriptions: {stats['total_transcriptions']}")
        print(f"   Recent activity (7 days): {stats['recent_activity']}")
        print(f"   Database path: {stats['database_path']}")
        print()
        print("   Languages:")
        for lang_info in stats['languages']:
            print(f"     - {lang_info['language']}: {lang_info['count']}")
        
        return stats
        
    except Exception as e:
        print(f"❌ Failed to get stats: {e}")
        return {}

def export_transcription(video_id: str, output_file: str, format: str = "json"):
    """Export transcription to file."""
    print(f"📤 Exporting transcription for video ID: {video_id}")
    
    try:
        database_service = DatabaseService()
        result = database_service.get_transcription_by_video_id(video_id)
        
        if not result:
            print(f"❌ Transcription not found for video ID: {video_id}")
            return False
        
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if format.lower() == "json":
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(result['data'], f, indent=2, ensure_ascii=False)
        elif format.lower() == "txt":
            with open(output_path, "w", encoding="utf-8") as f:
                data = result['data']
                f.write(f"Transcription of Video ID: {video_id}\n")
                f.write(f"Language: {data['language']}\n")
                f.write(f"Duration: {data['total_duration']:.2f}s\n")
                f.write("=" * 50 + "\n\n")
                
                for i, sentence in enumerate(data['sentences'], 1):
                    f.write(f"[{sentence['start']:.2f}s - {sentence['end']:.2f}s] ")
                    f.write(f"Sentence {i}: {sentence['text']}\n\n")
        else:
            print(f"❌ Unsupported format: {format}")
            return False
        
        print(f"✅ Transcription exported to: {output_path}")
        return True
        
    except Exception as e:
        print(f"❌ Export failed: {e}")
        return False

def remove_transcription(video_id: str):
    """Remove transcription by video ID."""
    print(f"📤 Removing transcription for video ID: {video_id}")
    database_service = DatabaseService()
    database_service.delete_transcription(video_id)

    print(f"✅ Transcription removed for video ID: {video_id}")
    return True

def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(
        description="YouTube Transcription CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Transcribe a YouTube video
  python youtube_cli.py transcribe "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
  
  # Get transcription by video ID
  python youtube_cli.py get dQw4w9WgXcQ
  
  # List all transcriptions
  python youtube_cli.py list --limit 20
  
  # Show database statistics
  python youtube_cli.py stats
  
  # Export transcription to file
  python youtube_cli.py export dQw4w9WgXcQ --output transcription.json
        """
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Transcribe command
    transcribe_parser = subparsers.add_parser("transcribe", help="Transcribe YouTube video")
    transcribe_parser.add_argument("url", help="YouTube video URL")
    transcribe_parser.add_argument("--divided-action", default="spacy", choices=["spacy", "llm"], help="Divided transcription method")
    transcribe_parser.add_argument("--no-cleanup", action="store_true", 
                                 help="Don't delete downloaded audio file")
    
    # Get command
    get_parser = subparsers.add_parser("get", help="Get transcription by video ID")
    get_parser.add_argument("video_id", help="YouTube video ID")
    
    # List command
    list_parser = subparsers.add_parser("list", help="List all transcriptions")
    list_parser.add_argument("--limit", type=int, default=10, 
                           help="Maximum number of results (default: 10)")
    
    # Stats command
    subparsers.add_parser("stats", help="Show database statistics")
    
    # Export command
    export_parser = subparsers.add_parser("export", help="Export transcription to file")
    export_parser.add_argument("video_id", help="YouTube video ID")
    export_parser.add_argument("--output", required=True, help="Output file path")
    export_parser.add_argument("--format", choices=["json", "txt"], default="json",
                             help="Output format (default: json)")

    remove_parser = subparsers.add_parser("remove", help="Remove transcription by video ID")
    remove_parser.add_argument("video_id", help="YouTube video ID")
    
    re_divide_parser = subparsers.add_parser("re-divide", help="Re-divide transcription by video ID")
    re_divide_parser.add_argument("video_id", help="YouTube video ID")
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    # Execute commands
    if args.command == "transcribe":
        transcribe_youtube_url(args.url, cleanup=not args.no_cleanup, divided_action=args.divided_action)
    
    elif args.command == "get":
        get_transcription(args.video_id)
    
    elif args.command == "list":
        list_transcriptions(args.limit)
    
    elif args.command == "stats":
        show_stats()
    
    elif args.command == "export":
        export_transcription(args.video_id, args.output, args.format)

    elif args.command == "remove":
        remove_transcription(args.video_id)

    elif args.command == "re-divide":
        re_divide_transcription(args.video_id)

if __name__ == "__main__":
    main()
