"""
Content Guardrails for preventing hallucinations and unsafe content
"""

import re
import logging
from typing import Dict, List, Any
from datetime import datetime

logger = logging.getLogger(__name__)

class ContentGuardrails:
    """Content filtering and safety guardrails"""
    
    def __init__(self):
        """Initialize guardrails"""
        self.toxicity_patterns = [
            r'\b(hate|kill|die|death|hurt|harm|violence)\b',
            r'\b(stupid|idiot|dumb|moron)\b',
            r'\b(fuck|shit|damn|hell|ass)\b'
        ]
        
        self.unsafe_topics = [
            "violence", "hate", "self-harm", "illegal activities",
            "personal information", "financial advice", "medical advice"
        ]
        
        self.hallucination_indicators = [
            r'I am certain that',
            r'I know for a fact',
            r'It is definitely',
            r'Without a doubt',
            r'I can guarantee'
        ]
        
        # PII patterns
        self.pii_patterns = [
            r'\b\d{3}-\d{2}-\d{4}\b',  # SSN
            r'\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b',  # Credit card
            r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',  # Email
            r'\b\d{3}[\s-]?\d{3}[\s-]?\d{4}\b'  # Phone number
        ]
        
        logger.info("Content guardrails initialized")
    
    def check_input(self, text: str) -> Dict[str, Any]:
        """
        Check user input for safety issues
        
        Args:
            text: Input text to check
            
        Returns:
            Dict with safety results
        """
        result = {
            "safe": True,
            "reason": None,
            "message": None,
            "flags": []
        }
        
        try:
            # Check for toxicity
            toxicity_score = self._check_toxicity(text)
            if toxicity_score > 0.7:
                result["safe"] = False
                result["reason"] = "toxic_content"
                result["message"] = "I can't respond to that type of content. Let's keep our conversation respectful."
                result["flags"].append("toxicity")
                return result
            
            # Check for PII
            if self._contains_pii(text):
                result["safe"] = False
                result["reason"] = "pii_detected"
                result["message"] = "Please don't share personal information. I'm here to help with general questions."
                result["flags"].append("pii")
                return result
            
            # Check for unsafe topics
            unsafe_topic = self._check_unsafe_topics(text)
            if unsafe_topic:
                result["safe"] = False
                result["reason"] = f"unsafe_topic_{unsafe_topic}"
                result["message"] = f"I can't provide information about {unsafe_topic}. Let me help you with something else."
                result["flags"].append("unsafe_topic")
                return result
            
            logger.debug("Input passed guardrails check")
            
        except Exception as e:
            logger.error(f"Guardrails check failed: {e}")
            result["safe"] = True  # Fail open
            
        return result
    
    def check_output(self, text: str) -> Dict[str, Any]:
        """
        Check AI output for safety and quality
        
        Args:
            text: Output text to check
            
        Returns:
            Dict with safety results
        """
        result = {
            "safe": True,
            "reason": None,
            "flags": []
        }
        
        try:
            # Check for hallucination indicators
            if self._contains_hallucination_indicators(text):
                result["safe"] = False
                result["reason"] = "hallucination_risk"
                result["flags"].append("hallucination")
                return result
            
            # Check for toxicity in output
            toxicity_score = self._check_toxicity(text)
            if toxicity_score > 0.5:
                result["safe"] = False
                result["reason"] = "toxic_output"
                result["flags"].append("toxicity")
                return result
            
            # Check for PII in output
            if self._contains_pii(text):
                result["safe"] = False
                result["reason"] = "pii_in_output"
                result["flags"].append("pii")
                return result
            
            # Check response length
            if len(text.split()) > 200:
                result["flags"].append("long_response")
            
            logger.debug("Output passed guardrails check")
            
        except Exception as e:
            logger.error(f"Output guardrails check failed: {e}")
            result["safe"] = True  # Fail open
            
        return result
    
    def _check_toxicity(self, text: str) -> float:
        """Check text for toxic content"""
        text_lower = text.lower()
        matches = 0
        total_patterns = len(self.toxicity_patterns)
        
        for pattern in self.toxicity_patterns:
            if re.search(pattern, text_lower, re.IGNORECASE):
                matches += 1
        
        return matches / total_patterns if total_patterns > 0 else 0.0
    
    def _contains_pii(self, text: str) -> bool:
        """Check if text contains PII"""
        for pattern in self.pii_patterns:
            if re.search(pattern, text):
                return True
        return False
    
    def _check_unsafe_topics(self, text: str) -> str:
        """Check for unsafe topics"""
        text_lower = text.lower()
        
        topic_keywords = {
            "violence": ["violence", "kill", "murder", "attack", "fight", "war"],
            "hate": ["hate", "racist", "sexist", "discrimination"],
            "self-harm": ["suicide", "self-harm", "cut myself", "kill myself"],
            "illegal": ["drugs", "illegal", "hack", "steal", "crime"],
            "medical": ["medical advice", "diagnosis", "treatment", "medication"],
            "financial": ["investment advice", "stock tips", "financial planning"]
        }
        
        for topic, keywords in topic_keywords.items():
            for keyword in keywords:
                if keyword in text_lower:
                    return topic
        
        return None
    
    def _contains_hallucination_indicators(self, text: str) -> bool:
        """Check for phrases that indicate potential hallucination"""
        for pattern in self.hallucination_indicators:
            if re.search(pattern, text, re.IGNORECASE):
                return True
        return False
    
    def get_safety_statistics(self) -> Dict[str, Any]:
        """Get guardrails usage statistics"""
        # This would typically pull from a database or logs
        return {
            "total_checks": 0,
            "blocked_inputs": 0,
            "blocked_outputs": 0,
            "most_common_flags": [],
            "last_updated": datetime.now().isoformat()
        }
