# Chat PDF with Gemini

A Streamlit application that allows you to upload PDF files and ask questions about their content using Google's Gemini AI.

## Features

- 📤 Upload multiple PDF files
- 🤖 Ask questions about PDF content
- 🔍 Semantic search using FAISS vector store
- 💬 AI-powered responses using Google Gemini

## Prerequisites

- Python 3.9 or higher
- Google API Key for Gemini

## Installation

1. Clone the repository:
```bash
git clone https://github.com/YOUR_USERNAME/chatpdf-gemini.git
cd chatpdf-gemini
```

2. Create a virtual environment:
```bash
python -m venv venv
venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Create a `.env` file with your Google API key:
```
GOOGLE_API_KEY=your_api_key_here
```

## Usage

Run the Streamlit app:
```bash
streamlit run chatpdf1.py
```

Then:
1. Open `http://localhost:8501` in your browser
2. Upload PDF files in the sidebar
3. Click "Submit & Process"
4. Ask questions about your PDFs

## File Structure

```
chatpdf-gemini/
├── chatpdf1.py          # Main Streamlit application
├── requirements.txt     # Python dependencies
├── .env                 # API keys (not tracked)
├── .gitignore          # Git ignore file
└── README.md           # This file
```

## Technologies Used

- **Streamlit** - Web interface
- **LangChain** - LLM framework
- **Google Generative AI** - Gemini API
- **FAISS** - Vector similarity search
- **PyPDF2** - PDF processing

## Troubleshooting

### Embedding Model Error
If you get a model not found error, ensure your Google API key is valid and has access to the Gemini API.

### PDF Extraction Failed
Some PDFs may be scanned images without extractable text. Use OCR-enabled PDFs or convert image PDFs to text first.

## License

MIT License

## Author

Your Name
