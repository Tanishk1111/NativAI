"""
Intent Classification for conversation routing
"""

import re
import logging
from typing import Dict, List, Any, Tuple
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class IntentResult:
    """Intent classification result"""
    intent: str
    confidence: float
    entities: Dict[str, Any]

class IntentClassifier:
    """Rule-based intent classifier with entity extraction"""
    
    def __init__(self):
        """Initialize intent classifier"""
        self.intent_patterns = {
            "greeting": [
                r'\b(hello|hi|hey|good morning|good afternoon|good evening)\b',
                r'\b(how are you|whats up|sup)\b'
            ],
            "question": [
                r'^\s*(what|how|why|when|where|who|which)\b',
                r'\b(can you|could you|would you|will you)\b',
                r'\?'
            ],
            "request": [
                r'\b(please|help me|can you help|assist)\b',
                r'\b(i need|i want|i would like)\b'
            ],
            "goodbye": [
                r'\b(bye|goodbye|see you|farewell|take care)\b',
                r'\b(good night|good day|have a good)\b'
            ],
            "thanks": [
                r'\b(thank you|thanks|appreciate|grateful)\b'
            ],
            "complaint": [
                r'\b(problem|issue|error|wrong|bad|terrible)\b',
                r'\b(not working|broken|failed)\b'
            ],
            "compliment": [
                r'\b(good|great|excellent|amazing|wonderful|perfect)\b',
                r'\b(love|like|enjoy|impressed)\b'
            ],
            "small_talk": [
                r'\b(weather|weekend|day|life|work|school)\b',
                r'\b(how was|tell me about|what about)\b'
            ]
        }
        
        self.entity_patterns = {
            "person": r'\b[A-Z][a-z]+\s+[A-Z][a-z]+\b',
            "location": r'\b(in|at|from|to)\s+[A-Z][a-z]+\b',
            "time": r'\b(today|tomorrow|yesterday|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b',
            "number": r'\b\d+\b',
            "email": r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            "date": r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b'
        }
        
        logger.info("Intent classifier initialized")
    
    def classify(self, text: str, language: str = "en") -> Dict[str, Any]:
        """
        Classify intent and extract entities
        
        Args:
            text: Input text
            language: Language code
            
        Returns:
            Dict with intent, confidence, and entities
        """
        try:
            # Clean text
            text_clean = text.strip().lower()
            
            # Score each intent
            intent_scores = {}
            for intent, patterns in self.intent_patterns.items():
                score = self._score_intent(text_clean, patterns)
                if score > 0:
                    intent_scores[intent] = score
            
            # Get best intent
            if intent_scores:
                best_intent = max(intent_scores.keys(), key=lambda k: intent_scores[k])
                confidence = intent_scores[best_intent]
            else:
                best_intent = "general"
                confidence = 0.5
            
            # Extract entities
            entities = self._extract_entities(text)
            
            result = {
                "intent": best_intent,
                "confidence": confidence,
                "entities": entities,
                "all_scores": intent_scores
            }
            
            logger.debug(f"Intent: {best_intent} (confidence: {confidence:.2f})")
            
            return result
            
        except Exception as e:
            logger.error(f"Intent classification failed: {e}")
            return {
                "intent": "general",
                "confidence": 0.5,
                "entities": {},
                "all_scores": {}
            }
    
    def _score_intent(self, text: str, patterns: List[str]) -> float:
        """Score text against intent patterns"""
        matches = 0
        total_patterns = len(patterns)
        
        for pattern in patterns:
            if re.search(pattern, text, re.IGNORECASE):
                matches += 1
        
        return matches / total_patterns if total_patterns > 0 else 0.0
    
    def _extract_entities(self, text: str) -> Dict[str, List[str]]:
        """Extract entities from text"""
        entities = {}
        
        for entity_type, pattern in self.entity_patterns.items():
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                entities[entity_type] = matches
        
        return entities
    
    def add_custom_intent(self, intent_name: str, patterns: List[str]) -> None:
        """Add custom intent patterns"""
        self.intent_patterns[intent_name] = patterns
        logger.info(f"Added custom intent: {intent_name}")
    
    def get_supported_intents(self) -> List[str]:
        """Get list of supported intents"""
        return list(self.intent_patterns.keys())
    
    def get_intent_patterns(self, intent: str) -> List[str]:
        """Get patterns for specific intent"""
        return self.intent_patterns.get(intent, [])
    
    def update_intent_patterns(self, intent: str, patterns: List[str]) -> None:
        """Update patterns for existing intent"""
        if intent in self.intent_patterns:
            self.intent_patterns[intent] = patterns
            logger.info(f"Updated patterns for intent: {intent}")
        else:
            logger.warning(f"Intent {intent} not found")
