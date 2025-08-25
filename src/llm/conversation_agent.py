"""
Conversation Agent with LangChain/LangGraph integration
"""

import json
import logging
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
from dataclasses import dataclass, asdict
from pathlib import Path

from langchain.llms import HuggingFacePipeline
from langchain.prompts import PromptTemplate
from langchain.chains import ConversationChain
from langchain.memory import ConversationBufferWindowMemory
from langchain.schema import BaseMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    TextGenerationPipeline,
    pipeline
)
import torch

from ..core.config import settings
from .guardrails import ContentGuardrails
from .intent_classifier import IntentClassifier

logger = logging.getLogger(__name__)

@dataclass
class ConversationState:
    """State for conversation flow"""
    user_input: str
    intent: str
    entities: Dict[str, Any]
    context: Dict[str, Any]
    response: str
    language: str
    confidence: float
    guardrails_passed: bool
    metadata: Dict[str, Any]

@dataclass
class AgentResponse:
    """Agent response structure"""
    text: str
    intent: str
    confidence: float
    language: str
    prosody_hints: Dict[str, Any]
    metadata: Dict[str, Any]
    processing_time: float

class ConversationAgent:
    """Multilingual conversation agent with deterministic flow"""
    
    def __init__(self, model_name: str = None, language: str = "en"):
        """
        Initialize conversation agent
        
        Args:
            model_name: HuggingFace model name
            language: Primary language
        """
        self.model_name = model_name or settings.DEFAULT_LLM_MODEL
        self.language = language
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Components
        self.tokenizer = None
        self.model = None
        self.llm_pipeline = None
        self.conversation_chain = None
        self.guardrails = ContentGuardrails()
        self.intent_classifier = IntentClassifier()
        
        # LangGraph setup
        self.workflow = None
        self.memory = MemorySaver()
        
        # Conversation history
        self.conversation_memory = ConversationBufferWindowMemory(
            k=10,  # Remember last 10 exchanges
            return_messages=True
        )
        
        logger.info(f"Initializing ConversationAgent with model: {self.model_name}")
        
    def load_model(self) -> None:
        """Load the language model"""
        try:
            logger.info(f"Loading model {self.model_name} on {self.device}")
            
            # Load tokenizer and model
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            
            # Add padding token if not present
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map="auto" if self.device == "cuda" else None,
                trust_remote_code=True
            )
            
            # Create text generation pipeline
            self.llm_pipeline = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                max_new_tokens=512,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.1,
                device=0 if self.device == "cuda" else -1
            )
            
            # Wrap in LangChain
            self.llm = HuggingFacePipeline(pipeline=self.llm_pipeline)
            
            # Setup conversation chain
            self._setup_conversation_chain()
            
            # Setup LangGraph workflow
            self._setup_workflow()
            
            logger.info("Model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def _setup_conversation_chain(self) -> None:
        """Setup the conversation chain with prompts"""
        
        # Multilingual prompt template
        prompt_template = """You are a helpful AI assistant that can communicate in multiple languages. 
You should:
1. Respond in the same language as the user
2. Be conversational and natural
3. Keep responses concise but informative
4. Be helpful and accurate
5. Maintain context from previous messages

Current conversation:
{history}

User: {input}
Assistant:"""
        
        prompt = PromptTemplate(
            input_variables=["history", "input"],
            template=prompt_template
        )
        
        self.conversation_chain = ConversationChain(
            llm=self.llm,
            prompt=prompt,
            memory=self.conversation_memory,
            verbose=False
        )
    
    def _setup_workflow(self) -> None:
        """Setup LangGraph workflow for deterministic processing"""
        
        # Create state graph
        workflow = StateGraph(ConversationState)
        
        # Add nodes
        workflow.add_node("classify_intent", self._classify_intent_node)
        workflow.add_node("apply_guardrails", self._apply_guardrails_node)
        workflow.add_node("generate_response", self._generate_response_node)
        workflow.add_node("post_process", self._post_process_node)
        
        # Add edges
        workflow.set_entry_point("classify_intent")
        workflow.add_edge("classify_intent", "apply_guardrails")
        workflow.add_edge("apply_guardrails", "generate_response")
        workflow.add_edge("generate_response", "post_process")
        workflow.add_edge("post_process", END)
        
        # Compile workflow
        self.workflow = workflow.compile(checkpointer=self.memory)
    
    def _classify_intent_node(self, state: ConversationState) -> ConversationState:
        """Classify user intent"""
        try:
            intent_result = self.intent_classifier.classify(state.user_input, state.language)
            state.intent = intent_result["intent"]
            state.entities = intent_result["entities"]
            state.confidence = intent_result["confidence"]
            
            logger.debug(f"Intent classified: {state.intent} (confidence: {state.confidence})")
            
        except Exception as e:
            logger.error(f"Intent classification failed: {e}")
            state.intent = "general"
            state.confidence = 0.5
            
        return state
    
    def _apply_guardrails_node(self, state: ConversationState) -> ConversationState:
        """Apply content guardrails"""
        try:
            guardrails_result = self.guardrails.check_input(state.user_input)
            state.guardrails_passed = guardrails_result["safe"]
            
            if not state.guardrails_passed:
                state.response = guardrails_result["message"]
                logger.warning(f"Guardrails triggered: {guardrails_result['reason']}")
            
        except Exception as e:
            logger.error(f"Guardrails check failed: {e}")
            state.guardrails_passed = True
            
        return state
    
    def _generate_response_node(self, state: ConversationState) -> ConversationState:
        """Generate AI response"""
        if not state.guardrails_passed:
            return state
            
        try:
            if self.conversation_chain is None:
                self.load_model()
            
            # Generate response using conversation chain
            response = self.conversation_chain.predict(input=state.user_input)
            
            # Clean up response
            response = self._clean_response(response, state.user_input)
            
            # Apply output guardrails
            output_check = self.guardrails.check_output(response)
            if not output_check["safe"]:
                response = "I apologize, but I cannot provide that response. Let me help you with something else."
                logger.warning(f"Output guardrails triggered: {output_check['reason']}")
            
            state.response = response
            
        except Exception as e:
            logger.error(f"Response generation failed: {e}")
            state.response = "I'm sorry, I encountered an error. Please try again."
            
        return state
    
    def _post_process_node(self, state: ConversationState) -> ConversationState:
        """Post-process response for TTS optimization"""
        try:
            # Add prosody hints for better TTS
            prosody_hints = self._generate_prosody_hints(state.response, state.intent)
            state.metadata["prosody_hints"] = prosody_hints
            
            # Optimize for TTS
            state.response = self._optimize_for_tts(state.response)
            
        except Exception as e:
            logger.error(f"Post-processing failed: {e}")
            
        return state
    
    def _clean_response(self, response: str, user_input: str) -> str:
        """Clean and format the response"""
        # Remove any repetition of user input
        if user_input.lower() in response.lower():
            response = response.replace(user_input, "").strip()
        
        # Remove common artifacts
        response = response.replace("User:", "").replace("Assistant:", "").strip()
        
        # Limit length
        if len(response) > settings.MAX_RESPONSE_LENGTH:
            response = response[:settings.MAX_RESPONSE_LENGTH] + "..."
        
        return response.strip()
    
    def _generate_prosody_hints(self, text: str, intent: str) -> Dict[str, Any]:
        """Generate prosody hints for TTS"""
        hints = {
            "speed": "normal",
            "pitch": "normal", 
            "emphasis": [],
            "pauses": []
        }
        
        # Adjust based on intent
        if intent == "question":
            hints["pitch"] = "rising"
        elif intent == "excitement":
            hints["speed"] = "fast"
            hints["pitch"] = "high"
        elif intent == "sadness":
            hints["speed"] = "slow"
            hints["pitch"] = "low"
        
        # Detect emphasis points
        if "!" in text:
            hints["emphasis"].extend([i for i, char in enumerate(text) if char == "!"])
        
        # Detect pause points
        for i, char in enumerate(text):
            if char in ",.;":
                hints["pauses"].append({"position": i, "duration": 0.3})
            elif char in ".?!":
                hints["pauses"].append({"position": i, "duration": 0.5})
        
        return hints
    
    def _optimize_for_tts(self, text: str) -> str:
        """Optimize text for TTS output"""
        # Expand abbreviations
        replacements = {
            "don't": "do not",
            "can't": "cannot", 
            "won't": "will not",
            "I'm": "I am",
            "you're": "you are",
            "it's": "it is",
            "that's": "that is"
        }
        
        for abbrev, expansion in replacements.items():
            text = text.replace(abbrev, expansion)
        
        # Ensure proper punctuation
        if not text.endswith(('.', '!', '?')):
            text += "."
        
        return text
    
    async def process_message(
        self, 
        user_input: str, 
        language: str = None,
        context: Dict[str, Any] = None
    ) -> AgentResponse:
        """
        Process user message and generate response
        
        Args:
            user_input: User's text input
            language: Language code
            context: Additional context
            
        Returns:
            AgentResponse object
        """
        import time
        start_time = time.time()
        
        if self.workflow is None:
            self.load_model()
        
        # Initialize state
        initial_state = ConversationState(
            user_input=user_input,
            intent="",
            entities={},
            context=context or {},
            response="",
            language=language or self.language,
            confidence=0.0,
            guardrails_passed=True,
            metadata={}
        )
        
        try:
            # Process through workflow
            config = {"configurable": {"thread_id": "main"}}
            final_state = await self.workflow.ainvoke(initial_state, config=config)
            
            processing_time = time.time() - start_time
            
            # Create response
            response = AgentResponse(
                text=final_state.response,
                intent=final_state.intent,
                confidence=final_state.confidence,
                language=final_state.language,
                prosody_hints=final_state.metadata.get("prosody_hints", {}),
                metadata=final_state.metadata,
                processing_time=processing_time
            )
            
            # Save conversation
            self._save_conversation(user_input, final_state.response, final_state.language)
            
            logger.info(f"Message processed in {processing_time:.2f}s")
            
            return response
            
        except Exception as e:
            logger.error(f"Message processing failed: {e}")
            processing_time = time.time() - start_time
            
            return AgentResponse(
                text="I apologize, but I encountered an error processing your message.",
                intent="error",
                confidence=0.0,
                language=language or self.language,
                prosody_hints={},
                metadata={"error": str(e)},
                processing_time=processing_time
            )
    
    def _save_conversation(self, user_input: str, response: str, language: str) -> None:
        """Save conversation to file"""
        try:
            conversation_file = settings.CONVERSATIONS_DIR / f"conversation_{datetime.now().strftime('%Y%m%d')}.jsonl"
            conversation_file.parent.mkdir(parents=True, exist_ok=True)
            
            conversation_entry = {
                "timestamp": datetime.now().isoformat(),
                "user_input": user_input,
                "assistant_response": response,
                "language": language
            }
            
            with open(conversation_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(conversation_entry, ensure_ascii=False) + "\n")
                
        except Exception as e:
            logger.error(f"Failed to save conversation: {e}")
    
    def clear_memory(self) -> None:
        """Clear conversation memory"""
        self.conversation_memory.clear()
        logger.info("Conversation memory cleared")
    
    def get_conversation_history(self) -> List[Dict[str, str]]:
        """Get conversation history"""
        try:
            messages = self.conversation_memory.chat_memory.messages
            history = []
            
            for message in messages:
                if isinstance(message, HumanMessage):
                    history.append({"role": "user", "content": message.content})
                elif isinstance(message, AIMessage):
                    history.append({"role": "assistant", "content": message.content})
            
            return history
            
        except Exception as e:
            logger.error(f"Failed to get conversation history: {e}")
            return []

# Global agent instance
_agent_instance = None

def get_agent_instance(language: str = "en") -> ConversationAgent:
    """Get global agent instance (singleton)"""
    global _agent_instance
    if _agent_instance is None:
        _agent_instance = ConversationAgent(language=language)
    return _agent_instance
