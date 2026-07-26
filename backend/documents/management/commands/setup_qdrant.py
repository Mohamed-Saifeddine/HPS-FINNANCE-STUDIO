import os

from django.core.management.base import BaseCommand
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, SparseVectorParams, VectorParams


class Command(BaseCommand):
    help = "Create (or confirm) the Qdrant collection used to store report chunk embeddings."

    def handle(self, *args, **options):
        client = QdrantClient(url=os.environ.get("QDRANT_URL", "http://localhost:6333"))
        collection_name = os.environ.get("QDRANT_COLLECTION", "report_chunks")
        vector_size = int(os.environ.get("EMBEDDING_DIM", 1024))

        if client.collection_exists(collection_name):
            self.stdout.write(self.style.WARNING(
                f"Collection '{collection_name}' already exists — nothing to do."
            ))
            return

        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                "dense": VectorParams(size=vector_size, distance=Distance.COSINE),
            },
            sparse_vectors_config={
                "sparse": SparseVectorParams(),
            },
        )

        self.stdout.write(self.style.SUCCESS(
            f"Collection '{collection_name}' created (dense={vector_size}d cosine, sparse=enabled)."
        ))
    