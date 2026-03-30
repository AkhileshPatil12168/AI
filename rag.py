import os
from dotenv import load_dotenv

# LangChain imports (modern working ones)
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS

from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)

from langchain_core.prompts import ChatPromptTemplate

# Load env
load_dotenv()

# 1. Load document
loader = TextLoader("data.txt")
documents = loader.load()
print(documents)

# 2. Split into chunks
splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
docs = splitter.split_documents(documents)
print(docs)

# 3. Embeddings (Gemini)
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)

# 4. Vector DB (FAISS)
vectorstore = FAISS.from_documents(docs, embeddings)
print(vectorstore)

# 5. Retriever
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 6. LLM (Gemini)
llm = ChatGoogleGenerativeAI(
    model="gemini-flash-latest",
    temperature=0
)

# 7. Prompt template
prompt = ChatPromptTemplate.from_template("""
Answer the question based only on the context below:

<context>
{context}
</context>

Question: {question}
""")

# 8. Chat loop (Manual RAG)
while True:
    query = input("\nAsk something (type 'exit'): ")
    if query.lower() == "exit":
        break

    # Retrieve relevant docs
    docs = retriever.invoke(query)

    # Combine context
    context = "\n\n".join([doc.page_content for doc in docs])

    # Create final prompt
    final_prompt = prompt.format(context=context, question=query)

    # Get response from Gemini
    response = llm.invoke(final_prompt)

    print("\nAnswer:", response.content[0]["text"])