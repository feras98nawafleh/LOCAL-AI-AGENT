# Import OllamaLLM to use Ollama's local language model
# This allows us to run LLMs locally without needing API keys or internet
from langchain_ollama.llms import OllamaLLM
# Import ChatPromptTemplate to structure our prompts in a consistent format
# This helps us inject variables (like reviews and questions) into our prompt
from langchain_core.prompts import ChatPromptTemplate
# Import the retriever we created in vector.py
# This retriever will search our vector database for relevant restaurant reviews
from vector import retriever

# Initialize the Ollama language model using llama3.2
# This is the model that will read the reviews and answer our questions
model = OllamaLLM(model="llama3.2")

# Define the prompt template that will be sent to the LLM
# Templates use curly braces {} as placeholders for variables we'll fill in later
template = """
You are an expert in answering questions Pizza restaurant reviews.

Here are some relevant reviews: {reviews}

Here is the question to answer: {question}
"""


# Create a ChatPromptTemplate from our template string
# This converts the template into a LangChain prompt object that can format inputs
prompt = ChatPromptTemplate.from_template(template)
# Create a chain by piping the prompt into the model
# The | operator connects components: prompt output becomes model input
# This creates an executable pipeline: template → formatted prompt → LLM → response
chain = prompt | model

# Start an infinite loop to continuously accept user questions
# This creates an interactive chat interface
while True:
  # Print separator for visual clarity in the console
  print("\n--------------------------------\n")
  # Prompt the user to enter a question or 'q' to quit
  # input() waits for user input and returns it as a string
  question = input("Enter a question: (q to quit)\n")
  # Check if user wants to quit the program
  if question == "q":
    # Break out of the loop to end the program
    break
  # Use the retriever to search the vector database
  # invoke() searches for the 5 most semantically similar reviews to the question
  # This implements the "Retrieval" part of RAG
  reviews = retriever.invoke(question)
  # Execute the chain with both the retrieved reviews and the user's question
  # This fills in the template placeholders and sends the complete prompt to the LLM
  # The LLM processes the reviews and generates an answer
  # This implements the "Augmented Generation" part of RAG
  response = chain.invoke({"reviews": reviews, "question": question})
  # Print the LLM's response to the user
  print(response)
  # Print separator for visual clarity
  print("\n--------------------------------\n")