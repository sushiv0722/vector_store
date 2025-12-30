from langchain_huggingface import HuggingFaceEmbeddings,ChatHuggingFace
import os 
from chromadb import chromadb
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_chroma import Chroma


load_dotenv()

print('env loaded ::',os.getenv("HUGGINGFACEHUB_API_TOKEN"))

llm=HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')

doc1=Document(
    page_content='virat kohli is is most consistent and successfull batsman in IPL history , know for his aggresive batting style and celebrations',
    metadata={'team':"RCB"}
)

doc2=Document(
    page_content='Rohit sharma is the most successfull captian in IPL , leading mumbai indians five titles , he know for is his calm amd compose nature and batting style ',
    metadata={'team':"mumbai Indian"}
)

doc3=Document(
    page_content='MS Dhoni know as thala , know as captain cool , he led CSK to multiple IPL title , he is know for his finishing game in the death overs ',
    metadata={'team':"CSK"}
)

doc4=Document(
    page_content='jasprit bumarah is considered as one of the best fast bowler of indian crickte team , playing for the mumbai indians in IPL , know for hius death bowling ',
    metadata={'team':"mumbai indians "}
)

doc5 = Document(
    page_content='ravindra jadeja is an dynamic alrounder in indian cricket known for his good at both batting and bowling capacity , representing CSK in IPL , his quality is to finish the game for opponent ',
    metadata={'team':"CSK"}
)

docs=[doc1,doc2,doc3,doc4,doc5]

# creating vector store 

vector_store=Chroma(
    embedding_function=llm,
    persist_directory='chroma_db',
    collection_name='sample'
)

# adding document in the vectoe store 

vector_store.add_documents(docs)

# view the document 

res=vector_store.get(include=['embeddings'])


# search document

res=vector_store.similarity_search(
    query='who among them are batsman ? ',
    k=2
)

# search with similarity score 

res=vector_store.similarity_search_with_score(
    query='who among them are the bowlers ?',
    k=3
)



# filtering over metadata 

res=vector_store.similarity_search_with_score(
    query='',
    filter={'team':"RCB"}
)

print(res)



