# 🎤 NativAI - Voice-First Multilingual Agent Platform

A sophisticated voice-first platform for creating and deploying realistic multilingual AI voice agents with near-zero hallucinations using advanced guardrails and deterministic flow mechanisms.

## ✨ Features

### 🗣️ Voice-First Architecture
- **Advanced ASR**: Whisper-based multilingual speech recognition with high accuracy
- **Intelligent LLM Processing**: Fine-tuned conversation agents with intent classification
- **Natural TTS**: Edge TTS with prosody optimization for realistic speech synthesis
- **Complete Pipeline**: Seamless ASR → NLU/LLM → TTS workflow

### 🌍 Multilingual Support
- **12+ Languages**: English, Spanish, French, German, Italian, Portuguese, Russian, Chinese, Japanese, Korean, Hindi, Arabic
- **Language Auto-Detection**: Automatic language identification from speech input
- **Cross-Lingual Conversations**: Switch languages mid-conversation

### 🛡️ Advanced Guardrails
- **Content Filtering**: Toxicity detection and inappropriate content blocking
- **Hallucination Prevention**: Deterministic flow mechanisms using LangChain/LangGraph
- **PII Protection**: Personal information detection and removal
- **Safety Checks**: Input/output validation with confidence scoring

### 🔧 Modular Platform
- **Agent Builder**: Create custom voice agents with personality configuration
- **API-First**: RESTful APIs for easy integration
- **WebSocket Support**: Real-time conversation streaming
- **Web Interface**: Beautiful modern UI for agent management

### 🎯 TTS Optimization
- **Prosody Hints**: Intelligent emphasis, pauses, and speech pattern optimization
- **Voice Selection**: Multiple neural voices per language
- **Audio Processing**: Noise reduction, normalization, and quality enhancement

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- GPU recommended for faster processing
- Microphone access for voice input

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/Tanishk1111/NativAI.git
cd NativAI
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Configure environment**
```bash
cp config.env.example .env
# Edit .env with your settings
```

4. **Run the platform**
```bash
python main.py
```

5. **Access the interface**
Open http://localhost:8000 in your browser

## 📖 API Documentation

### 🎤 ASR Endpoints

#### Transcribe Audio
```http
POST /api/v1/asr/transcribe
Content-Type: multipart/form-data

{
  "audio_file": "audio.wav",
  "language": "en" (optional)
}
```

#### Get Supported Languages
```http
GET /api/v1/asr/languages
```

### 🧠 LLM Endpoints

#### Chat Completion
```http
POST /api/v1/llm/chat
Content-Type: application/json

{
  "message": "Hello, how are you?",
  "language": "en",
  "agent_id": "default"
}
```

#### Conversation History
```http
GET /api/v1/llm/conversation-history
```

#### Clear History
```http
POST /api/v1/llm/clear-history
```

### 🔊 TTS Endpoints

#### Synthesize Text
```http
POST /api/v1/tts/synthesize
Content-Type: application/json

{
  "text": "Hello, this is a test.",
  "language": "en",
  "context": {
    "prosody_hints": {
      "speed": "normal",
      "pitch": "normal",
      "emphasis": []
    }
  }
}
```

#### Get Available Voices
```http
GET /api/v1/tts/voices?language=en
```

### 🎯 Voice Agent Endpoints

#### Complete Voice Processing
```http
POST /api/v1/voice-agent/process
Content-Type: multipart/form-data

{
  "audio_file": "input.wav",
  "language": "en"
}
```

#### Create Voice Agent
```http
POST /api/v1/voice-agent/create
Content-Type: application/json

{
  "name": "Customer Service Bot",
  "description": "Helpful customer service assistant",
  "language": "en",
  "voice": "en-US-JennyNeural",
  "personality": "professional",
  "system_prompt": "You are a helpful customer service representative."
}
```

#### List Voice Agents
```http
GET /api/v1/voice-agent/list
```

### 🌐 WebSocket

#### Real-time Conversation
```javascript
const ws = new WebSocket('ws://localhost:8000/api/v1/ws/conversation');

ws.send(JSON.stringify({
  "message": "Hello!",
  "language": "en"
}));

ws.onmessage = (event) => {
  const response = JSON.parse(event.data);
  console.log(response.text);
};
```

## 🏗️ Architecture

### System Components

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│       ASR       │    │    LLM/NLU      │    │       TTS       │
│   (Whisper)     │───▶│  (LangChain)    │───▶│   (Edge TTS)    │
│                 │    │                 │    │                 │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────────────────────────────────────────────────────┐
│                     API Gateway                                  │
│               (FastAPI + WebSocket)                             │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                   Web Interface                                 │
│            (HTML5 + WebRTC + Modern UI)                        │
└─────────────────────────────────────────────────────────────────┘
```

### LangGraph Flow

```
Input → Intent Classification → Guardrails → LLM Processing → Post-Processing → Output
  │              │                 │              │               │           │
  ▼              ▼                 ▼              ▼               ▼           ▼
Language      Entity           Content         Response        Prosody      TTS
Detection    Extraction        Filtering       Generation      Hints       Ready
```

## 🔧 Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `HOST` | Server host | `0.0.0.0` |
| `PORT` | Server port | `8000` |
| `DEFAULT_ASR_MODEL` | Whisper model size | `whisper-base` |
| `DEFAULT_LLM_MODEL` | HuggingFace model | `microsoft/DialoGPT-medium` |
| `MAX_RESPONSE_LENGTH` | Max response tokens | `500` |
| `TOXICITY_THRESHOLD` | Safety threshold | `0.7` |

### Model Selection

#### ASR Models (Whisper)
- `tiny` - Fastest, least accurate
- `base` - Good balance (recommended)
- `small` - Better accuracy
- `medium` - High accuracy
- `large` - Best accuracy, slower

#### LLM Models
- `microsoft/DialoGPT-medium` - Conversational (default)
- `facebook/blenderbot-400M-distill` - Engaging conversations
- `microsoft/DialoGPT-large` - More sophisticated responses

## 🛠️ Development

### Project Structure
```
NativAI/
├── src/
│   ├── asr/                 # Speech Recognition
│   │   └── whisper_asr.py
│   ├── llm/                 # Language Processing
│   │   ├── conversation_agent.py
│   │   ├── guardrails.py
│   │   └── intent_classifier.py
│   ├── tts/                 # Text-to-Speech
│   │   └── multilingual_tts.py
│   ├── api/                 # API Routes
│   │   └── routes.py
│   ├── frontend/            # Web Interface
│   │   └── templates/
│   └── core/                # Core Components
│       ├── config.py
│       └── logger.py
├── data/                    # Data Storage
│   ├── audio/
│   ├── models/
│   └── conversations/
├── logs/                    # Application Logs
├── main.py                  # Application Entry
└── requirements.txt         # Dependencies
```

### Adding Custom Languages

1. **Update configuration**
```python
# src/core/config.py
SUPPORTED_LANGUAGES = ["en", "es", "fr", "your_language"]
```

2. **Add TTS voice mapping**
```python
# src/tts/multilingual_tts.py
self.language_voice_map = {
    "your_language": "voice-name-neural"
}
```

3. **Update intent patterns**
```python
# src/llm/intent_classifier.py
# Add language-specific patterns
```

### Custom Guardrails

```python
# src/llm/guardrails.py
def add_custom_rule(self, rule_name, pattern, action):
    """Add custom content filtering rule"""
    self.custom_rules[rule_name] = {
        "pattern": pattern,
        "action": action
    }
```

## 📊 Performance

### Benchmarks
- **ASR Latency**: ~200-500ms (depending on model size)
- **LLM Processing**: ~300-800ms (depending on model and length)
- **TTS Generation**: ~100-300ms
- **Total Pipeline**: ~600-1600ms end-to-end

### Optimization Tips
1. Use GPU acceleration for faster processing
2. Choose appropriate model sizes for your use case
3. Implement audio streaming for real-time feel
4. Cache frequent responses
5. Use WebSocket for reduced latency

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **OpenAI Whisper** for excellent multilingual ASR
- **Microsoft Edge TTS** for high-quality neural voices
- **LangChain/LangGraph** for conversation flow management
- **HuggingFace Transformers** for language model infrastructure
- **FastAPI** for modern API framework

## 📞 Support

- 📧 Email: [your-email@example.com]
- 💬 Discord: [Your Discord Server]
- 🐛 Issues: [GitHub Issues](https://github.com/Tanishk1111/NativAI/issues)
- 📚 Documentation: [Wiki](https://github.com/Tanishk1111/NativAI/wiki)

---

<div align="center">
  <strong>Built with ❤️ for the voice-first future</strong>
</div>
