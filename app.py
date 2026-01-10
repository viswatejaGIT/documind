# import requirements
import streamlit as st
import tempfile
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# page setup
st.set_page_config(page_title="DocuMind", layout="wide")

#css
st.markdown("""
<style>
.stApp {
    background-color: #FFFFE0;
}
</style>
""", unsafe_allow_html=True)

#session storage
if "messages" not in st.session_state:
    st.session_state.messages = []
if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None
if "retriever" not in st.session_state:
    st.session_state.retriever = None
if "conversation" not in st.session_state:
    st.session_state.conversation = []

# helper functions

# embedding function
@st.cache_resource
def get_embeddings():
    return HuggingFaceBgeEmbeddings(
        model_name="BAAI/bge-small-en-v1.5",
        model_kwargs={"device": "cpu"}
    ) 

# function to process uploaded file
def process_pdf_file(uploaded_file):
    """
    This function takes a PDF file and converts it into a searchable format
    Step 1: Save the uploaded file to computer temporarily
    Step 2: Read all text from the PDF
    Step 3: Break text into small pieces (chunks)
    Step 4: Convert text pieces to numbers (embeddings)
    Step 5: Store everything in a searchable database
    """
    
    # Step 1: Create a temporary file on the computer to save the PDF
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        # Get the PDF data from Streamlit and write it to the temp file
        pdf_data = uploaded_file.getvalue()  # Get the actual PDF bytes
        temp_file.write(pdf_data)            # Save it to temp file
        temp_file_path = temp_file.name      # Remember where we saved it
    
    try:
        # Step 2: Read the PDF and extract all text
        pdf_reader = PyPDFLoader(temp_file_path)  # Create PDF reader
        all_pages = pdf_reader.load()             # Read every page
        
        # Step 3: Break the text into smaller pieces
        # Why? Because AI works better with small chunks than huge documents
        text_cutter = RecursiveCharacterTextSplitter(
            chunk_size=1500,      # Each piece will be 1500 characters long
            chunk_overlap=300     # Overlap 300 characters between pieces
        )
        small_pieces = text_cutter.split_documents(all_pages)
        
        # Step 4: Convert text to numbers (embeddings)
        # Why? Computers can't search text directly, they need numbers
        embedding_model = get_embeddings()  # Get the text-to-numbers converter
        
        # Step 5: Create searchable database
        # FAISS is like Google for your document - it finds relevant pieces fast
        searchable_database = FAISS.from_documents(small_pieces, embedding_model)
        
        # Return the searchable database
        return searchable_database
        
    except Exception as error:
        # If something goes wrong, handle it nicely
        error_message = str(error)
        
        # Check if PDF is password protected
        if "cryptography" in error_message:
            raise Exception("This PDF is password protected. Please use an unlocked PDF.")
        else:
            # Some other error happened
            raise Exception(f"Could not process PDF: {error_message}")
    
    finally:
        # Step 6: Clean up - delete the temporary file
        # This happens no matter what (success or error)
        os.unlink(temp_file_path)  # Delete the temp file from computer

# function to setup AI chat system
def setup_chat_system(vector_store):
    """
    This function creates an AI chat system that can answer questions about your PDF
    Step 1: Connect to Google Gemini (the AI brain)
    Step 2: Create a document searcher
    Step 3: Create instructions for the AI
    Step 4: Build the complete question-answering pipeline
    """
    
    # Step 1: Connect to Google Gemini (the AI that will answer questions)
    ai_model = ChatGoogleGenerativeAI(
        model="gemini-flash-latest",                 # Use Gemini 1.0 Pro model
        temperature=0,                           # Make answers consistent (not random)
        google_api_key=st.secrets["GEMINI_API_KEY"]  # secret API key
    )
    
    # Step 2: Create a document searcher
    # This will find the most relevant parts of your PDF for each question
    document_searcher = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 4,        # Return top 4 most relevant chunks
            "fetch_k": 20  # Look through 20 candidates first, then pick best 4
        }
    )
    
    # Step 3: Create instructions for the AI
    # This tells the AI: "Only use the document I give you, don't make stuff up"
    ai_instructions = ChatPromptTemplate.from_template(
        """You are a helpful assistant. First read the question provided by user then think of how you can effectively answer.
        Answer the question using ONLY the information provided below. if answer required more content provide it. Also respont like human for any general chats like "hi","thanks"
        
        Document Information:
        {context}
        
        User Question: {question}
        
        Your Answer:"""
    )
    
    # Step 4: Create a helper function to combine multiple document chunks
    def combine_document_chunks(document_list):
        """Takes multiple document pieces and joins them with double line breaks"""
        combined_text = ""
        for doc in document_list:
            combined_text += doc.page_content + "\n\n"
        return combined_text
    
    # Step 5: Build the complete AI pipeline
    # This is like an assembly line: Question → Search → Format → AI → Answer
    complete_ai_system = (
        {
            "context": document_searcher | combine_document_chunks,  # Find & combine relevant docs
            "question": RunnablePassthrough()                       # Pass the question through unchanged
        }
        | ai_instructions      # Add the instructions template
        | ai_model            # Send to Gemini for processing
        | StrOutputParser()   # Convert AI response to clean text
    )
    
    # Return both the complete system and the searcher (for showing sources later)
    return complete_ai_system, document_searcher

# Create a sidebar on the left side of the screen
with st.sidebar:
    # Add a title to the sidebar
    st.title("Upload PDF")
    
    # Create a file upload widget
    # This lets users drag and drop or browse for PDF files
    uploaded_file = st.file_uploader(
        "Choose a PDF file",                    # Text shown above the upload box
        type="pdf",                            # Only allow PDF files
        help="Upload a PDF document to chat with"  # Tooltip when user hovers
    )
    
    # Create "Process Documents" button
    process_button_clicked = st.button("Process Documents", type="primary")
    
    # Check if the user clicked the process button
    if process_button_clicked:
        
        # First, check if user actually uploaded a file
        if uploaded_file is not None:
            
            # Show a spinning loading message while processing
            with st.spinner("Processing document..."):
                
                try:
                    # Step 1: Convert PDF to searchable format
                    processed_pdf = process_pdf_file(uploaded_file)
                    
                    # Step 2: Set up the AI chat system
                    ai_system, document_finder = setup_chat_system(processed_pdf)
                    st.session_state.rag_chain = ai_system
                    st.session_state.retriever = document_finder
                    
                    # Step 3: Clear any old conversation history
                    # Start fresh for the new document
                    st.session_state.conversation = []
                    
                    # Step 4: Show success message to user
                    st.success("Document processed successfully!")
                    
                except Exception as error:
                    # If anything goes wrong, show a friendly error message
                    error_message = str(error)
                    st.error(f"Something went wrong: {error_message}")
        
        else:
            # User clicked process but didn't upload a file
            st.error("Please upload a PDF file first.")

# main app

# ========== MAIN PAGE TITLE ==========
# Create a big centered title using HTML styling
st.markdown(
    "<h1 style='text-align: center; font-size: 3rem;'>DocuMind</h1>", 
    unsafe_allow_html=True  # Allow HTML tags to work
)

# Create a smaller centered subtitle
st.markdown(
    "<p style='text-align: center;'>Chat with your documents using AI</p>", 
    unsafe_allow_html=True
)

# ========== DISPLAY CHAT HISTORY ==========
# Loop through all previous messages and show them
for message in st.session_state.conversation:
    
    # Create a chat bubble for this message (user or assistant)
    with st.chat_message(message["role"]):
        
        # Show the message content
        st.markdown(message["content"])

# ========== CHAT INPUT BOX ==========
# Create the input box where users type their questions
user_question = st.chat_input("Ask something about your document...")

# Check if user typed something and pressed Enter
if user_question:
    
    # First check: Is the AI system ready?
    if st.session_state.rag_chain is None:
        # No PDF has been processed yet
        st.warning("Upload a PDF first!")
    
    else:
        # Add user message to conversation
        st.session_state.conversation.append({"role": "user", "content": user_question})
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(user_question)
        
        # Get AI response
        with st.chat_message("assistant"):
            with st.spinner("let me think..."):
                try:
                    # Get answer from AI system
                    ai_response = st.session_state.rag_chain.invoke(user_question)
                    st.markdown(ai_response)
                    
                    # Add AI response to conversation
                    st.session_state.conversation.append({"role": "assistant", "content": ai_response})
                    
                except Exception as error:
                    error_msg = f"Error: {str(error)}"
                    st.error(error_msg)
                    st.session_state.conversation.append({"role": "assistant", "content": error_msg})
                