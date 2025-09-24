# Setup

Base on local llm service

## Running local llm service

```
vllm serve google/gemma-3-4b-it --gpu_memory_utilization=0.5 --max_model_len=1024
```

## Running the service

```
python web_app.py
```

# Others

## ReDivide transcription

```
python youtube_cli.py re-divide <video_id>
```

## Remember activate venv with uv

```
source .venv/bin/activate
```
