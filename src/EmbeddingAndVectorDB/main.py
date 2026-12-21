from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance, Filter, FieldCondition, MatchValue, SearchParams

model = 'all-MiniLM-L6-v2'

#Get Qdrant client instance
qdrant = QdrantClient(url="http://localhost:6333")


def greet(name: str = "world") -> str:
        return f"Hello, {name}!"


def main() -> None:
    embedder = SentenceTransformer(model)
    docs = ["Dogs are loyal and friendly domestic animals.",              # text_1
    "Cats are independent and curious creatures.",                    # text_2
    "The Milky Way galaxy contains over 200 billion stars."           # text_3
    ]
    embeddings = embedder.encode(docs)
    print("Embeddings shape:", embeddings.shape); # this will print (3,384) here 3 is the number of documents and 384 is the embedding dimension for the 'all-MiniLM-L6-v2' model.

    query = "What are the characteristics of domestic animals?"
    query_embedding = embedder.encode([query])

    print("Query embedding shape:", query_embedding.shape); # this will print (1,384) here 1 is the number of queries and 384 is the embedding dimension for the 'all-MiniLM-L6-v2' model.

    score_1 = embedder.similarity(query_embedding, embeddings[0])
    print(f"Similarity score between query and text_1: {score_1}")
    score_2 = embedder.similarity(query_embedding, embeddings[1])
    print(f"Similarity score between query and text_2: {score_2}")
    score_3 = embedder.similarity(query_embedding, embeddings[2])
    print(f"Similarity score between query and text_3: {score_3}")  

    # Storing the data in vector database qdrant
    
    COLLECTION_NAME = "docs"
    DIM = embedder.get_embedding_dimension()

#Create collection similar to table in relational database
    if qdrant.collection_exists(COLLECTION_NAME):
            print(f"Collection '{COLLECTION_NAME}' already exists.")
    else:
        qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=DIM, distance=Distance.COSINE)
        )

# Create points to be inserted into the collection similar to a row in a relational database
    points = [
          PointStruct( 
                id=idx, 
                vector=embeddings[idx].tolist(), 
                payload={"text": doc}
                ) for idx, doc in enumerate(docs)
    ]

    # Inserting the points into the collection
    response=qdrant.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
        wait=True   # waits till all the points are inserted into the collection
    )
    print(response.status)

    #Query the collection to find the most similar document to the query, we have query and query enbedding created above we wil use that to query the collection

    results = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=embedder.encode(query).tolist(),
        limit=3,  # number of results to return
        score_threshold=0.30
    )

    for r in results.points:
        print(f"Score: {r.score:.4f} | {r.payload['text']}")

    
# with embedder we used similarity function to find the similarity between the query and the documents, but with qdrant we can use the search function to find the most similar document to the query. The search function returns a list of results, each result contains the id of the document, the score and the payload which contains the text of the document.




if __name__ == "__main__":
    main()
