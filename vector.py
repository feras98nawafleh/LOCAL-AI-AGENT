# Import OllamaEmbeddings to create vector embeddings using Ollama's local embedding model
from langchain_ollama import OllamaEmbeddings
# Import Chroma vector database for storing and retrieving document embeddings
from langchain_chroma import Chroma
# Import Document class to structure our data in LangChain's expected format
from langchain_core.documents import Document
# Import os module to check if database directory exists
import os
# Import pandas to read and manipulate CSV data
import pandas as pd

# Read the CSV file containing restaurant reviews into a pandas DataFrame
# This loads all the review data (Title, Review, Rating, Date) into memory
df = pd.read_csv("Data/realistic_restaurant_reviews.csv")

# Initialize the Ollama embeddings model using 'mxbai-embed-large'
# This model converts text into numerical vectors that capture semantic meaning
# We need this to transform reviews into searchable embeddings
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

# Define the directory path where our Chroma vector database will be stored
# This allows the database to persist between runs so we don't re-embed documents every time
db_location = "./chroma_langchain_db"

# Check if the database already exists
# If the directory doesn't exist, we need to add all documents
# If it does exist, we can load the existing embeddings and skip re-processing
add_documents = not os.path.exists(db_location)

# Only create Document objects if we need to add them (first run)
if add_documents:
  # Initialize empty list to hold all Document objects
  documents = []
  # Initialize empty list to hold unique IDs for each document
  ids = []

  # Iterate through each row in the DataFrame
  # index is the row number, row is a pandas Series with the row data
  for index, row in df.iterrows():
    # Create a LangChain Document object for each review
    document = Document(
      # Combine title and review text as the main searchable content
      # This is what will be embedded and searched against
      page_content = row["Title"] + " " + row["Review"],
      # Store rating and date as metadata for potential filtering or display
      metadata = {"rating": row["Rating"], "date": row["Date"]},
      # Use the DataFrame index as a unique identifier for each document
      id = str(index)
    )
    # Add the document ID to our ids list
    ids.append(str(index))
    # Add the Document object to our documents list
    documents.append(document)

# Initialize or load the Chroma vector store
# from_documents creates a new database from documents if it doesn't exist
# or loads an existing one from persist_directory if it does
vector_store = Chroma.from_documents(
  # Name the collection for organizational purposes
  collection_name = "restaurant_reviews",
  # Specify where to save/load the database from disk
  persist_directory = db_location,
  # Pass our embeddings model so Chroma knows how to convert text to vectors
  embedding = embeddings,
  # Pass the documents to be embedded (only matters on first run)
  documents = documents
)

# Only add documents to the vector store if this is the first run
# This prevents duplicate entries on subsequent runs
if add_documents:
  vector_store.add_documents(documents = documents, ids = ids)


# Create a retriever interface from the vector store
# This provides a simple way to search for relevant documents
retriever = vector_store.as_retriever(
  # Configure to return the top 5 most relevant documents for each query
  # k=5 means we get 5 reviews that are semantically similar to the question
  search_kwargs={"k": 5}
)