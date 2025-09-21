from openai import OpenAI
import re
from concurrent.futures import ThreadPoolExecutor
import json_repair
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict

import logging
logger = logging.getLogger(__name__)

@dataclass
class WordTimestamp:
    """Represents a word with its timestamp information."""
    word: str
    start: float
    end: float
    confidence: Optional[float] = None

@dataclass
class SentenceChunk:
    """Represents a sentence chunk with word-level timestamps."""
    text: str
    start: float
    end: float
    words: List[WordTimestamp]
    sentence_index: int
    word_count: int
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "text": self.text,
            "start": self.start,
            "end": self.end,
            "words": [asdict(word) for word in self.words],
            "sentence_index": self.sentence_index,
            "word_count": self.word_count,
            "duration": round(self.end - self.start, 2)
        }

class Spliter:
  def __init__(self):
    self.client = OpenAI(base_url="http://localhost:8000/v1")

  @property
  def nlp(self):
    if not hasattr(self, '_nlp'):
      import spacy
      self._nlp = spacy.load("en_core_web_sm")
    return self._nlp

  def _split_with_llm(self, content):
    """使用LLM将内容分割成语义块"""
    prompt = f"""
Split the input content into very short semantic chunks. Each chunk should be 2-8 words maximum.

Output rules:
Return only valid JSON, no extra words, back-ticks, or line-breaks.
Structure: {{"chunks": ["chunk1", "chunk2", ...]}}
Keep original wording, punctuation, and spelling.
Never break inside multi-word proper nouns.

## Example  
The idea that machines could one day replace human workers has been around since the industrial revolution.

{{"chunks": ["The idea", "that machines could one day replace human workers", "has been around", "since the industrial revolution."]}}

## Content
{content}
  """
    response = self.client.chat.completions.create(
      # model="microsoft/Phi-4-mini-instruct",
      model="google/gemma-3-4b-it",
      messages=[
        {"role": "system", "content": "you are a helpful assistant."},
        {"role": "user", "content": prompt}],
      temperature=0.3,
      top_p=0.95,
      response_format={"type": "json_object"},
      extra_body={"chat_template_kwargs": {"enable_thinking": False}}
    )
    try:
      return json_repair.loads(response.choices[0].message.content)
    except Exception as e:
      logger.error(f"Failed to split content: {e}")
      return [content]

  def split_content(self, content):
    """统一执行分割、检查、修复三个步骤"""
    # 步骤1: 使用LLM分割
    result = self._split_with_llm(content)
    return result

  def split_sentences_with_punctuation(self, text):
      """分句并保留句号和问号"""
      sentences = re.split(r'([.!?])', text.strip())
      result = []
      for i in range(0, len(sentences), 2):
          if i + 1 < len(sentences):
              sentence = sentences[i] + sentences[i + 1]
              if sentence.strip():
                  result.append(sentence.strip())
          elif sentences[i].strip():
              result.append(sentences[i].strip())
      return result

  def process_sentences_concurrently(self, sentences, max_workers=5):
      """并发处理句子"""
      with ThreadPoolExecutor(max_workers=max_workers) as executor:
          results = list(executor.map(self.split_content, sentences))
      return results

  def split_sentences(self, content):
    sentences = self.split_sentences_with_punctuation(content)
    results = self.process_sentences_concurrently(sentences, 16)
    chunks = []
    for result in results:
        chunks.extend(result['chunks'])

    pos_idx = 0
    for i in range(len(chunks)):
        if chunks[i].strip() in ['', '?', '.', '!']:
            chunks[pos_idx] += chunks[i].strip()
            chunks[i] = ''
        else:
            pos_idx = i
    chunks = [chunk for chunk in chunks if chunk and chunk != '']
    print(f"chunks: {chunks}")
    return chunks

  def _divide_content_into_sentence_chunks_spacy(self, content: str) -> List[str]:
        doc = self.nlp(content)
        chunks = []
        
        for sent in doc.sents:
            sentence_chunks = self._create_semantic_chunks_from_sentence(sent)
            chunks.extend(sentence_chunks)
        
        return chunks

  def _create_semantic_chunks_from_sentence(self, sent) -> List[str]:
      """
      Create semantic chunks from a spaCy sentence using linguistic features.
      
      This method groups words based on:
      1. Noun phrases (e.g., "the weirdest thing")
      2. Verb phrases with auxiliaries (e.g., "you know")
      3. Prepositional phrases (e.g., "in the morning")
      4. Named entities
      5. Coordinated conjunctions
      """
      chunks = []
      current_chunk = []
      tokens = list(sent)
      i = 0
      
      while i < len(tokens):
          token = tokens[i]
          
          # Handle hyphenated words (e.g., "Ray-Ban", "state-of-the-art")
          if token.text == "-" and i > 0 and i < len(tokens) - 1:
              # Check if this is a hyphen between word parts
              prev_token = tokens[i - 1]
              next_token = tokens[i + 1]
              if (not prev_token.is_space and not prev_token.is_punct and 
                  not next_token.is_space and not next_token.is_punct):
                  # This is a hyphen connecting words, include it in current chunk
                  if current_chunk:
                      current_chunk.append(token.text)
                  i += 1
                  continue
          
          # Skip other punctuation and spaces
          if token.is_punct or token.is_space:
              if current_chunk:
                  chunks.append(" ".join(current_chunk))
                  current_chunk = []
              i += 1
              continue
          
          # Handle noun phrases
          if token.pos_ in ["DET", "ADJ"] or token.dep_ in ["det", "amod"]:
              # Start collecting a noun phrase
              phrase_tokens = []
              j = i
              while j < len(tokens) and (
                  tokens[j].pos_ in ["DET", "ADJ", "NOUN", "PROPN"] or
                  tokens[j].dep_ in ["det", "amod", "compound", "nmod"] or
                  (tokens[j].pos_ == "ADP" and j < len(tokens) - 1 and tokens[j+1].pos_ in ["NOUN", "PROPN"]) or
                  (tokens[j].text == "-" and j > 0 and j < len(tokens) - 1 and 
                    not tokens[j-1].is_space and not tokens[j+1].is_space)
              ):
                  if not tokens[j].is_space and not (tokens[j].is_punct and tokens[j].text != "-"):
                      phrase_tokens.append(tokens[j].text)
                  j += 1
              
              if phrase_tokens:
                  if current_chunk:
                      chunks.append(" ".join(current_chunk))
                      current_chunk = []
                  chunks.append(" ".join(phrase_tokens))
                  i = j
                  continue
          
          # Handle verb phrases with auxiliaries
          if token.pos_ in ["AUX", "VERB"] and token.dep_ in ["aux", "auxpass", "cop"]:
              verb_phrase = []
              j = i
              while j < len(tokens) and (
                  tokens[j].pos_ in ["AUX", "VERB", "PART"] or
                  (tokens[j].dep_ in ["aux", "auxpass", "cop", "neg"] and tokens[j].pos_ != "PUNCT") or
                  (tokens[j].text == "-" and j > 0 and j < len(tokens) - 1 and 
                    not tokens[j-1].is_space and not tokens[j+1].is_space)
              ):
                  if not tokens[j].is_space and not (tokens[j].is_punct and tokens[j].text != "-"):
                      verb_phrase.append(tokens[j].text)
                  j += 1
              
              if verb_phrase:
                  if current_chunk:
                      chunks.append(" ".join(current_chunk))
                      current_chunk = []
                  chunks.append(" ".join(verb_phrase))
                  i = j
                  continue
          
          # Handle prepositional phrases
          if token.pos_ == "ADP":
              prep_phrase = [token.text]
              j = i + 1
              while j < len(tokens) and (
                  tokens[j].pos_ in ["DET", "ADJ", "NOUN", "PROPN"] or
                  tokens[j].dep_ in ["det", "amod", "pobj"] or
                  (tokens[j].text == "-" and j > 0 and j < len(tokens) - 1 and 
                    not tokens[j-1].is_space and not tokens[j+1].is_space)
              ):
                  if not tokens[j].is_space and not (tokens[j].is_punct and tokens[j].text != "-"):
                      prep_phrase.append(tokens[j].text)
                  j += 1
              
              if len(prep_phrase) > 1:
                  if current_chunk:
                      chunks.append(" ".join(current_chunk))
                      current_chunk = []
                  chunks.append(" ".join(prep_phrase))
                  i = j
                  continue
          
          # Handle coordinating conjunctions
          if token.pos_ == "CCONJ":
              if current_chunk:
                  chunks.append(" ".join(current_chunk))
                  current_chunk = []
              # Include conjunction with next element if it's short
              if i + 1 < len(tokens) and not tokens[i + 1].is_punct:
                  chunks.append(token.text + " " + tokens[i + 1].text)
                  i += 2
              else:
                  chunks.append(token.text)
                  i += 1
              continue
          
          # Handle named entities
          if token.ent_type_:
              entity_tokens = []
              j = i
              current_ent = token.ent_type_
              while j < len(tokens) and tokens[j].ent_type_ == current_ent:
                  if not tokens[j].is_space and not (tokens[j].is_punct and tokens[j].text != "-"):
                      entity_tokens.append(tokens[j].text)
                  j += 1
              
              if entity_tokens:
                  if current_chunk:
                      chunks.append(" ".join(current_chunk))
                      current_chunk = []
                  chunks.append(" ".join(entity_tokens))
                  i = j
                  continue
          
          # Handle common multi-word expressions
          text_ahead = " ".join([t.text.lower() for t in tokens[i:min(i+3, len(tokens))] if not (t.is_punct and t.text != "-")])
          common_phrases = [
              "you know", "i think", "i mean", "of course", "by the way", 
              "in fact", "for example", "such as", "as well", "at least",
              "at most", "so far", "right now", "over there", "up here"
          ]
          
          for phrase in common_phrases:
              if text_ahead.startswith(phrase):
                  if current_chunk:
                      chunks.append(" ".join(current_chunk))
                      current_chunk = []
                  phrase_words = phrase.split()
                  chunks.append(" ".join([tokens[i + j].text for j in range(len(phrase_words))]))
                  i += len(phrase_words)
                  break
          else:
              # Default: add single token to current chunk
              current_chunk.append(token.text)
              
              # Limit chunk size to 4 words maximum
              if len(current_chunk) >= 4:
                  chunks.append(" ".join(current_chunk))
                  current_chunk = []
              
              i += 1
      
      # Add remaining tokens
      if current_chunk:
          chunks.append(" ".join(current_chunk))
      
      # Clean up and filter chunks
      cleaned_chunks = []
      for chunk in chunks:
          chunk = chunk.strip()
          if chunk and not chunk.isspace():
              # Clean up spacing around punctuation
              chunk = re.sub(r'\s+([.!?,:;])', r'\1', chunk)
              chunk = re.sub(r'([.!?,:;])\s*$', r'\1', chunk)
              cleaned_chunks.append(chunk)
      
      return cleaned_chunks

  def _extract_word_timestamps(self, whisper_result: Dict) -> List[WordTimestamp]:
    """Extract word-level timestamps from Whisper result."""
    word_timestamps = []
    
    for segment in whisper_result.get("segments", []):
        for word_info in segment.get("words", []):
            word_timestamps.append(WordTimestamp(
                word=word_info["word"].strip(),
                start=word_info["start"],
                end=word_info["end"],
                confidence=word_info.get("probability")
            ))
    
    return word_timestamps

  def create_semantic_chunks(self, whisper_result: Dict, use_spacy: bool = True) -> List[SentenceChunk]:
      sentence_chunks = []

      if use_spacy:
          semantic_chunks = self._divide_content_into_sentence_chunks_spacy(whisper_result["text"])
      else:
          semantic_chunks = self.split_sentences(whisper_result["text"])

      word_timestamps = self._extract_word_timestamps(whisper_result)

      stack = []
      index = 0
      for i in range(len(word_timestamps)):
          word = word_timestamps[i].word
          stack.append(word)
          
          current_chunk = " ".join(stack)
          current_chunk_words = re.sub(r'[\W_]+', '', current_chunk)
          current_chunk_words_semantic = re.sub(r'[\W_]+', '', semantic_chunks[index])
          if len(current_chunk_words) >= len(current_chunk_words_semantic):
              headIndex = i - len(stack) + 1
              sentence_chunks.append(SentenceChunk(
                  text=current_chunk.replace(" -", "-"),
                  start=word_timestamps[headIndex].start,
                  end=word_timestamps[i].end,
                  words=word_timestamps[headIndex:i + 1],
                  sentence_index=len(sentence_chunks),
                  word_count=len(stack)
              ))
              stack = []
              index += 1

      if stack:
          sentence_chunks.append(SentenceChunk(
              text=" ".join(stack),
              start=word_timestamps[len(word_timestamps) - len(stack)].start,
              end=word_timestamps[len(word_timestamps) - 1].end,
              words=word_timestamps[len(word_timestamps) - len(stack):len(word_timestamps)],
              sentence_index=len(sentence_chunks),
              word_count=len(stack)
          ))

      return sentence_chunks