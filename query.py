import argparse
from dotenv import load_dotenv
from langchain.vectorstores import Chroma
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.chat_models import ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate


load_dotenv()


CHROMA_PATH = "chroma_db1"

def main():
    """
    Main function to run the query interface.
    """
  
    embeddings = OpenAIEmbeddings()

 
    db = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings
    )

    # k is number of chunks
    retriever = db.as_retriever(search_kwargs={"k": 5})


    llm = ChatOpenAI(model_name="gpt-4o", temperature=0)

    # Create custom prompt template
    prompt_template = """Return the most vital information from the provided chunks. Try not to include anything extra.

Context: {context}

Question: {question}

Answer:"""

    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )

    # retrieval chain
    # "stuff" is a chain type that simply "stuffs" the retrieved documents into the prompt
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt}
    )

    print("--- Query Interface Ready ---")
    print("Type your question and press Enter. Type 'exit' or 'quit' to end.")

   
    while True:
        query = input("\n> ")
        if query.lower() in ["exit", "quit"]:
            break
        if not query.strip():
            continue

        # answer from chain
        result = qa_chain({"query": query})

      
        print("\nAnswer:", result["result"])

        
        print("\nSources:")
        for doc in result["source_documents"]:
            print(f"- {doc.metadata.get('source', 'Unknown')}, page {doc.metadata.get('page', 'N/A')}")


if __name__ == "__main__":
    main()