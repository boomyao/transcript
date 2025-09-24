from openai import OpenAI
import re
from concurrent.futures import ThreadPoolExecutor
import json_repair
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict
import statistics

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

  def _normalize_text(self, s: str) -> str:
    """Normalize awkward spaces around punctuation, hyphens, and decimals.

    Examples handled:
    - "Ray -Ban" or "Ray- Ban" -> "Ray-Ban"
    - "1 .5" or "1. 5" -> "1.5"
    - Remove space before , ; : ! ? and .
    - Collapse multiple spaces
    """
    if not isinstance(s, str) or not s:
      return s
    # Fix decimals with spaces: 1 .5 -> 1.5
    s = re.sub(r'(?<=\d)\s*\.\s*(?=\d)', '.', s)
    # Tighten hyphens only between letters: Ray - Ban -> Ray-Ban
    s = re.sub(r'(?<=[A-Za-z])\s*-\s*(?=[A-Za-z])', '-', s)
    # Remove spaces before common punctuation
    s = re.sub(r'\s+([,;:!?])', r'\1', s)
    s = re.sub(r'\s+\.', '.', s)
    # Remove spaces before closing brackets
    s = re.sub(r'\s+([)\]\}])', r'\1', s)
    # Normalize multiple spaces
    s = re.sub(r'\s{2,}', ' ', s)
    return s.strip()

  @property
  def nlp(self):
    if not hasattr(self, '_nlp'):
      import spacy
      self._nlp = spacy.load("en_core_web_sm")
    return self._nlp

  def _split_with_llm(self, content):
    prompt = f"""
Split the input content into very short semantic chunks. Each chunk should be 2-8 words maximum.

Output rules:
Return only valid JSON, no extra words, back-ticks, or line-breaks.
Structure: {{"chunks": ["chunk1", "chunk2", ...]}}
Keep original wording, punctuation, and spelling.
Never break inside multi-word proper nouns.
Keep original order of chunks.

## Example  
The idea that machines could one day replace human workers has been around since the industrial revolution.

{{"chunks": ["The idea", "that machines could one day replace human workers", "has been around", "since the industrial revolution."]}}

## Content
{content}
  """
    response = self.client.chat.completions.create(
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
    result = self._split_with_llm(content)
    if re.sub(r'[\W_]+', '', " ".join(result["chunks"])) != re.sub(r'[\W_]+', '', content):
      return {"chunks": [content]}
    return result

  def split_sentences_with_punctuation(self, text):
      if not isinstance(text, str) or not text.strip():
          return []

      content = text.strip()

      DOT_PLACEHOLDER = "∯"

      content = re.sub(r'(\d)\.(\d)', r'\1' + DOT_PLACEHOLDER + r'\2', content)

      def _acronym_repl(m):
          return m.group(0).replace('.', DOT_PLACEHOLDER)
      content = re.sub(r'\b(?:[A-Za-z]\.){2,}', _acronym_repl, content)

      abbreviations = (
          "Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|Mt|vs|etc|No|Fig|Inc|Ltd|Co|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec|Ave|Rd|Blvd|Dept|Est|Ref|cf|al|e\\.g|i\\.e"
      )
      content = re.sub(
          rf'\b(?:{abbreviations})\.',
          lambda m: m.group(0)[:-1] + DOT_PLACEHOLDER,
          content,
          flags=re.IGNORECASE,
      )

      content = re.sub(r'\b([A-Za-z])\.(?=\s+[A-Z])', r'\1' + DOT_PLACEHOLDER, content)

      content = re.sub(r'\.{4,}', '...', content)

      sentence_pattern = re.compile(
          r"""
          (                                  
              .*?                            
              (?:                            
                  \.{3}                     
                | …{1,2}                     
                | [.!?。！？]                 
              )
              (?:[)\]\}\uFF09\u3011\u201D\u2019\"']+)?
          )
          (?=\s+|$)                          
          """,
          re.VERBOSE | re.S,
      )

      sentences = [m.group(1).strip() for m in sentence_pattern.finditer(content)]

      if not sentences:
          sentences = [content.strip()]

      sentences = [s.replace(DOT_PLACEHOLDER, '.') for s in sentences]

      cleaned = []
      for seg in sentences:
          if not seg:
              continue
          stripped = seg.strip()
          if len(stripped) <= 3 and all(ch in '.,!?。！？…' for ch in stripped):
              if cleaned:
                  cleaned[-1] += stripped
              else:
                  cleaned.append(stripped)
          else:
              cleaned.append(seg)

      return cleaned

  def process_sentences_concurrently(self, sentences, max_workers=5):
      with ThreadPoolExecutor(max_workers=max_workers) as executor:
          results = list(executor.map(self.split_content, sentences))
      return results

  def split_sentences(self, content):
    # sentences = self.split_sentences_with_punctuation(content)
    doc = self.nlp(content)
    sentences = [sent.text for sent in doc.sents]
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
            chunk = self._normalize_text(chunk)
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

  def create_semantic_chunks_by_timing(
    self,
    whisper_result: Dict,
    max_words_limit: int = 6
  ) -> List[SentenceChunk]:
    chunks = []

    def split_part_by_prepositions(sentence: List[WordTimestamp]) -> List[List[WordTimestamp]]:
      """Split a list of WordTimestamp by common English prepositions.

      Keeps preposition with the following object phrase when possible.
      If no prepositions found, returns the original list as a single part.
      """
      if not sentence:
        return []

      # Common prepositions list (lowercase)
      preps = {
        "of", "in", "to", "for", "with", "on", "at", "from", "by", "about",
        "as", "into", "like", "through", "after", "over", "between", "out",
        "against", "during", "without", "before", "under", "around", "among",
        "within", "upon", "past", "near", "since", "beyond", "below", "above",
        "behind", "across", "toward", "towards"
      }

      indices = [i for i, w in enumerate(sentence) if w.word.strip(" ,.;:!?\"'\-\n\t").lower() in preps]
      if not indices:
        return [sentence]

      parts: List[List[WordTimestamp]] = []
      start_idx = 0
      for idx in indices:
        if idx > start_idx:
          parts.append(sentence[start_idx:idx])
        # include the preposition in the next span
        start_idx = idx
      if start_idx < len(sentence):
        parts.append(sentence[start_idx:])

      # Merge tiny leading/trailing fragments to keep natural phrases
      merged: List[List[WordTimestamp]] = []
      for part in parts:
        if not part:
          continue
        if merged and len(part) <= 1:
          merged[-1].extend(part)
        else:
          merged.append(part)
      return merged if merged else [sentence]

    def split_sentence_by_gap(sentence: List[WordTimestamp]) -> List[List[WordTimestamp]]:
      parts = []
      words = []
      average_gap = sum(sentence[i + 1].start - sentence[i].end for i in range(len(sentence) - 1)) / (len(sentence) - 1)
      for i in range(len(sentence)):
        words.append(sentence[i])
        if i < len(sentence) - 1 and sentence[i + 1].start - sentence[i].end > average_gap:
          if len(words) <= max_words_limit:
            parts.append(words)
          else:
            # Prefer splitting by prepositions; fallback to duration-based
            split_by_prep = split_part_by_prepositions(words)
            if len(split_by_prep) == 1:
              parts.extend(split_part_by_word_duration(words))
            else:
              parts.extend(split_by_prep)
          words = []
      if words:
        if len(words) <= max_words_limit:
          parts.append(words)
        else:
          split_by_prep = split_part_by_prepositions(words)
          if len(split_by_prep) == 1:
            parts.extend(split_part_by_word_duration(words))
          else:
            parts.extend(split_by_prep)
      return parts

    def split_part_by_word_duration(sentence: List[WordTimestamp]) -> List[List[WordTimestamp]]:
      parts = []
      words = []
      
      per_char_times = [(word.end - word.start) / len(word.word) for word in sentence]
      average_time = sum(per_char_times) / len(per_char_times)
      for i in range(len(sentence)):
        if per_char_times[i] > average_time and len(sentence[i].word) > 1:
          if len(words) > 0:
            parts.append(words)
          words = [sentence[i]]
        else:
          words.append(sentence[i])
      if words:
        parts.append(words)
      return parts

    word_timestamps = self._extract_word_timestamps(whisper_result)
    current_words = []
    for i in range(len(word_timestamps)):
      current_words.append(word_timestamps[i])
      word = word_timestamps[i].word
      if word[-1] in [',', '.', '!', '?', ':', ';']:
        if len(current_words) <= max_words_limit:
          chunks.append(current_words)
        else:
          chunks.extend(split_sentence_by_gap(current_words))
        current_words = []

    if current_words:
      chunks.append(current_words)

    sentence_chunks = []
    for chunk in chunks:
      sentence_chunks.append(SentenceChunk(
        text=self._normalize_text(" ".join([word.word for word in chunk])),
        start=chunk[0].start,
        end=chunk[-1].end,
        words=chunk,
        sentence_index=len(sentence_chunks),
        word_count=len(chunk)
      ))
    return sentence_chunks

  def match_semantic_chunks_into_word_timestamps(self, whisper_result: Dict, semantic_chunks: List[str]) -> List[SentenceChunk]:
    sentence_chunks = []
    word_timestamps = self._extract_word_timestamps(whisper_result)

    stack = []
    index = 0
    for i in range(len(word_timestamps)):
        if index >= len(semantic_chunks):
            # No more semantic targets; dump remainder as one chunk and stop
            if stack:
                headIndex = i - len(stack)
                sentence_chunks.append(SentenceChunk(
                    text=self._normalize_text(" ".join(stack)),
                    start=word_timestamps[headIndex].start,
                    end=word_timestamps[i - 1].end,
                    words=word_timestamps[headIndex:i],
                    sentence_index=len(sentence_chunks),
                    word_count=len(stack)
                ))
            stack = []
            break
        word = word_timestamps[i].word
        stack.append(word)
        
        current_chunk = " ".join(stack)
        current_chunk_words = re.sub(r'[\W_]+', '', current_chunk)
        current_chunk_words_semantic = re.sub(r'[\W_]+', '', semantic_chunks[index])
        if len(current_chunk_words) >= len(current_chunk_words_semantic):
            headIndex = i - len(stack) + 1
            sentence_chunks.append(SentenceChunk(
                text=self._normalize_text(current_chunk),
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
            text=self._normalize_text(" ".join(stack)),
            start=word_timestamps[len(word_timestamps) - len(stack)].start,
            end=word_timestamps[len(word_timestamps) - 1].end,
            words=word_timestamps[len(word_timestamps) - len(stack):len(word_timestamps)],
            sentence_index=len(sentence_chunks),
            word_count=len(stack)
        ))

    return sentence_chunks

  def create_semantic_chunks_by_llm(self, whisper_result: Dict) -> List[SentenceChunk]:
    semantic_chunks = self.split_sentences(whisper_result["text"])
    return self.match_semantic_chunks_into_word_timestamps(whisper_result, semantic_chunks)

  def create_semantic_chunks_by_spacy(self, whisper_result: Dict) -> List[SentenceChunk]:
    semantic_chunks = self._divide_content_into_sentence_chunks_spacy(whisper_result["text"])
    return self.match_semantic_chunks_into_word_timestamps(whisper_result, semantic_chunks)


  def create_semantic_chunks(self, whisper_result: Dict, chunking: str = "spacy") -> List[SentenceChunk]:
    if chunking == "timing":
        return self.create_semantic_chunks_by_timing(whisper_result)
    elif chunking == "spacy":
        return self.create_semantic_chunks_by_spacy(whisper_result)
    elif chunking == "llm":
        return self.create_semantic_chunks_by_llm(whisper_result)
    else:
        raise ValueError(f"Invalid chunking method: {chunking}")