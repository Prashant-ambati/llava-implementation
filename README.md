# LLaVA Implementation

[Showcase](https://prashant-ambati.github.io/Prashant-ambati/showcases/vision-token-lab/) · **[Open live app](https://prashant-ambati.github.io/llava-implementation/)** · [App source](docs/demo.js) · No sign-in required

Explore how image resolution and patch size affect the context budget of a vision-language model.

This calculator runs entirely in the browser. It assumes a square image, one token per patch and no pooling or special tokens. It does not perform model inference or upload an image. The linked Space is a separate model interface.

### Worked token-budget example

At the default 336 px resolution and 14 px patch width, the grid is 24 × 24, giving 576 tokens for one image. With 512 text tokens and a 4,096-token context, 1,088 tokens are used and 3,008 remain for output. Reserving 512 answer tokens leaves a total image-token budget of 3,072 after subtracting text and answer tokens, enough for five 336 px images under these assumptions. At 672 px, each image takes 2,304 tokens, so only one fits. Real models may resize or compress images and add special tokens; consult the model's processor for its actual count.

Run locally with `python3 -m http.server 8000 --directory docs` and open http://localhost:8000.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Gradio](https://img.shields.io/badge/Gradio-4.44.1-orange.svg)](https://gradio.app/)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/Prashant26am/llava-chat)

## 📝 About

This repository contains an experimental LLaVA (Large Language and Vision Assistant) integration and a lightweight visual-token calculator. The following describe the intended model functionality, not verified inference results.

### 🎯 Key Features

- **Multimodal Understanding**
  - Seamless integration of vision and language models
  - Real-time image analysis and description
  - Natural language interaction about visual content
  - Support for various image types and formats

- **Model Architecture**
  - Configured model: `liuhaotian/llava-v1.5-7b` (`src/configs/settings.py`)
  - Transformers processor and model wrapper (`src/models/llava_model.py`)
  - CPU/CUDA device selection; confirm actual compatibility before deployment

- **User Interface**
  - Modern Gradio-based web interface
  - Real-time image processing
  - Interactive chat experience
  - Customizable generation parameters
  - Responsive design for all devices

- **Technical Highlights**
  - CPU-optimized implementation
  - Memory-efficient model loading
  - Fast inference with optimized settings
  - Robust error handling and logging
  - Easy deployment on Hugging Face Spaces

### 🛠️ Technology Stack

- **Core Technologies**
  - PyTorch for deep learning
  - Transformers for model architecture
  - Gradio for web interface
  - FastAPI for backend services
  - Hugging Face for model hosting

- **Development Tools**
  - Pre-commit hooks for code quality
  - GitHub Actions for CI/CD
  - Comprehensive testing suite
  - Detailed documentation
  - Development guidelines

### 🌟 Use Cases

- **Image Understanding**
  - Scene description and analysis
  - Object detection and recognition
  - Visual question answering
  - Image-based conversations

- **Applications**
  - Educational tools
  - Content moderation
  - Visual assistance
  - Research and development
  - Creative content generation

### 🔄 Project Status

- **Package Version**: 0.1.0 (see `pyproject.toml`)
- **Status**: Experimental model integration; the browser calculator is a separate reproducible demo.
- **Production Readiness**: Not established. Model startup and inference require integration testing.
- **Community Support**: Open for contributions

### 📊 Performance

- **Model Size**: Determined by the configured checkpoint
- **Response Time / Memory / Scalability**: Not benchmarked here; results depend on the model, hardware and generation settings.

### 🤝 Community

- **Contributions**: Open for pull requests
- **Issues**: Active issue tracking
- **Documentation**: Comprehensive guides
- **Support**: Community-driven help

### 🔮 Future Roadmap

- [ ] Support for video processing
- [ ] Additional model variants
- [ ] Enhanced memory optimization
- [ ] Extended API capabilities
- [ ] More interactive features

### 📚 Resources

- [Paper](https://arxiv.org/abs/2304.08485)
- [Documentation](docs/)
- [API Reference](docs/api/)
- [Examples](examples/)
- [Contributing Guide](CONTRIBUTING.md)

## 🌟 Features

- **Modern Web Interface**
  - Beautiful Gradio-based UI
  - Real-time image analysis
  - Interactive chat experience
  - Responsive design

- **Advanced AI Capabilities**
  - LLaVA-style model integration
  - Model configuration is in `src/configs/settings.py`
  - Multimodal understanding
  - Natural conversation flow

- **Developer Friendly**
  - Clean, modular codebase
  - Comprehensive documentation
  - Easy deployment options
  - Extensible architecture

## 📋 Project Structure

```
llava_implementation/
├── src/                    # Source code
│   ├── api/               # API endpoints and FastAPI app
│   ├── models/            # Model implementations
│   ├── utils/             # Utility functions
│   └── configs/           # Configuration files
├── tests/                 # Test suite
├── docs/                  # Documentation
│   ├── api/              # API documentation
│   ├── examples/         # Usage examples
│   └── guides/           # User and developer guides
├── assets/               # Static assets
│   ├── images/          # Example images
│   └── icons/           # UI icons
├── scripts/              # Utility scripts
└── examples/             # Example images for the web interface
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended)
- Git

### Installation

1. Clone the repository:
```bash
git clone https://github.com/Prashant-ambati/llava-implementation.git
cd llava-implementation
```

2. Create and activate a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

### Running Locally

1. From the repository root, start the experimental model service as a module (the source uses relative imports):
```bash
python -m src.api.app
```

The current API initializer and model wrapper have different constructor signatures. Resolve that integration mismatch and verify model loading before treating this service as working. The static calculator above does not require this service or model weights.

2. If the service starts, open:
```
http://localhost:7860
```

## 🌐 Web Deployment

### Hugging Face Spaces

The repository links to a separate Hugging Face Space:
- [Live Demo](https://huggingface.co/spaces/Prashant26am/llava-chat)
- Deployment and availability depend on the linked Space and successful CI; this README does not establish current inference availability.

### Local Deployment

For local deployment:
```bash
# Build the application
python -m build

# Run the experimental service from the repository root
python -m src.api.app
```

## 📚 Documentation

- [API Documentation](docs/api/README.md)
- [User Guide](docs/guides/user_guide.md)
- [Developer Guide](docs/guides/developer_guide.md)
- [Examples](docs/examples/README.md)

## 🛠️ Development

### Running Tests

```bash
pytest tests/
```

### Code Style

This project follows PEP 8 guidelines. To check your code:

```bash
flake8 src/
black src/
```

### Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [LLaVA Paper](https://arxiv.org/abs/2304.08485) by Microsoft Research
- [Gradio](https://gradio.app/) for the web interface
- [Hugging Face](https://huggingface.co/) for model hosting
- [Vicuna](https://lmsys.org/blog/2023-03-30-vicuna/) for the language model
- [CLIP](https://openai.com/research/clip) for the vision model

## 📞 Contact

- GitHub Issues: [Report a bug](https://github.com/Prashant-ambati/llava-implementation/issues)
- Email: prashantambati12@gmail.com

## Browser workspace

Use the run library to save up to 12 reports in this browser and compare them side by side. Export a current run as CSV or JSON, or import a JSON report from this app. Reports include entered text and results. Review them before sharing. Uploaded image pixels are excluded.
