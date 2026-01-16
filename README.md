# Local AI Agent - Restaurant Review RAG System

A Retrieval-Augmented Generation (RAG) system that allows you to ask natural language questions about pizza restaurant reviews. The system uses local AI models through Ollama to retrieve relevant reviews and generate contextual answers.

![Screenshot from conversation](./Data/conversation_screenshot.png)


## What Does This Do?

This project demonstrates a complete RAG pipeline:
- **Loads restaurant reviews** from a CSV file
- **Creates embeddings** using a local embedding model
- **Stores vectors** in a Chroma database for fast semantic search
- **Retrieves relevant reviews** based on user questions
- **Generates answers** using a local LLM with the retrieved context

All processing happens locally on your machine - no API keys or internet connection required!

## Prerequisites

- Python 3.8 or higher
- [Ollama](https://ollama.com) installed on your system

## Setup Instructions

### 1. Install Ollama

Download and install Ollama from [https://ollama.com](https://ollama.com)

### 2. Download Required Models

After installing Ollama, pull the required models:

```bash
# Download the embedding model (used to convert text to vectors)
ollama pull mxbai-embed-large

# Download the language model (used to answer questions)
ollama pull llama3.2
```

### 3. Set Up Python Virtual Environment

Create and activate a virtual environment:

**On Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**On macOS/Linux:**
```bash
python -m venv venv
source venv/bin/activate
```

### 4. Install Dependencies

With your virtual environment activated, install the required packages:

```bash
pip install -r requirements.txt
```

## Running the Application

Make sure your virtual environment is activated and Ollama is running, then:

```bash
python main.py
```

The first time you run the application, it will:
1. Read all restaurant reviews from the CSV file
2. Generate embeddings for each review
3. Store them in the Chroma vector database (this may take a moment)

On subsequent runs, it will load the existing database instantly.

## Usage

Once running, you'll see a prompt where you can ask questions about the restaurant reviews:

```
Enter a question: (q to quit)
```

**Example questions:**
- "What do customers say about the pizza quality?"
- "Are there any complaints about service?"
- "Which restaurants have the best atmosphere?"
- "What are the most common positive comments?"

Type `q` to quit the application.

## How It Works

1. **vector.py**: Sets up the vector database
   - Reads restaurant reviews from CSV
   - Creates embeddings using `mxbai-embed-large`
   - Stores embeddings in Chroma vector database
   - Exposes a retriever that finds the 5 most relevant reviews

2. **main.py**: Runs the interactive chat loop
   - Takes user questions
   - Retrieves relevant reviews using semantic search
   - Passes reviews and question to the LLM
   - Displays the generated answer

## Project Structure

```
local-AI-agent/
├── Data/
│   └── realistic_restaurant_reviews.csv  # Restaurant review dataset
├── chroma_langchain_db/                   # Vector database (created on first run)
├── main.py                                # Main application loop
├── vector.py                              # Vector database setup
├── requirements.txt                       # Python dependencies
└── README.md                              # This file
```

## Dependencies

- **langchain**: Framework for building LLM applications
- **langchain-ollama**: Ollama integration for LangChain
- **langchain-chroma**: Chroma vector database integration
- **pandas**: Data manipulation library for reading CSV

## Notes

- The vector database is created in the `chroma_langchain_db` directory on first run
- Subsequent runs will reuse the existing database for faster startup
- All AI processing happens locally on your machine
- The quality of answers depends on the relevance of reviews in your dataset
