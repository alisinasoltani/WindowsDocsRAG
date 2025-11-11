"""
Interactive Document Semantic Search System with Smart Caching
Indexes documents with vector embeddings and enables semantic search
"""

import os
import json
import hashlib
import warnings
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import numpy as np
from sentence_transformers import SentenceTransformer
import docx
import PyPDF2

# Suppress PDF warnings
warnings.filterwarnings('ignore', category=PyPDF2.errors.PdfReadWarning)

class DocumentSearchSystem:
    def __init__(self, cache_dir='document_cache', model_name='paraphrase-multilingual-mpnet-base-v2'):
        """
        Initialize the search system with a sentence transformer model
        
        Args:
            cache_dir: Directory to store cache files
            model_name: Embedding model to use. Options:
                - 'paraphrase-multilingual-mpnet-base-v2': Best for Persian/multilingual (default)
                - 'paraphrase-multilingual-MiniLM-L12-v2': Faster, good quality
                - 'all-MiniLM-L6-v2': English only (fastest)
        """
        print(f"Loading embedding model: {model_name}")
        print("Note: First-time download may take a few minutes...")
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.documents = []
        self.embeddings = []
        
        # Create cache directory if it doesn't exist
        os.makedirs(cache_dir, exist_ok=True)
    
    def _generate_cache_key(self, directory_path: str, extensions: List[str],
                           modified_after: Optional[str], modified_before: Optional[str],
                           created_after: Optional[str], created_before: Optional[str],
                           min_pages: Optional[int], max_pages: Optional[int]) -> str:
        """Generate a unique cache key based on indexing parameters"""
        params = {
            'directory': str(Path(directory_path).resolve()),
            'extensions': sorted(extensions),
            'modified_after': modified_after,
            'modified_before': modified_before,
            'created_after': created_after,
            'created_before': created_before,
            'min_pages': min_pages,
            'max_pages': max_pages,
            'model': self.model_name
        }
        
        # Create hash from parameters
        param_str = json.dumps(params, sort_keys=True)
        cache_hash = hashlib.md5(param_str.encode()).hexdigest()
        return cache_hash
    
    def _get_cache_path(self, cache_key: str) -> str:
        """Get the full path for a cache file"""
        return os.path.join(self.cache_dir, f"index_{cache_key}.json")
    
    def _save_cache_metadata(self, cache_key: str, params: dict):
        """Save metadata about the cache for user reference"""
        metadata_path = os.path.join(self.cache_dir, f"meta_{cache_key}.json")
        metadata = {
            'created_at': datetime.now().isoformat(),
            'parameters': params
        }
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
    
    def _load_cache_metadata(self, cache_key: str) -> Optional[dict]:
        """Load cache metadata"""
        metadata_path = os.path.join(self.cache_dir, f"meta_{cache_key}.json")
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return None
    
    def extract_text_from_docx(self, filepath: str) -> List[str]:
        """Extract text from Word document, page by page approximation"""
        try:
            # Check if it's actually a .docx file (not an old .doc or corrupted)
            if not filepath.endswith('.docx'):
                # Skip .doc files or add warning
                print(f"Skipping old .doc format (use .docx): {os.path.basename(filepath)}")
                return []
            
            doc = docx.Document(filepath)
            # Word doesn't have explicit pages, so we group by paragraphs
            text_chunks = []
            current_chunk = []
            words_in_chunk = 0
            
            for para in doc.paragraphs:
                if para.text.strip():
                    current_chunk.append(para.text)
                    words_in_chunk += len(para.text.split())
                    
                    # Approximate page: ~300 words per page
                    if words_in_chunk >= 300:
                        text_chunks.append('\n'.join(current_chunk))
                        current_chunk = []
                        words_in_chunk = 0
            
            if current_chunk:
                text_chunks.append('\n'.join(current_chunk))
            
            return text_chunks
        except Exception as e:
            print(f"Error reading {filepath}: {e}")
            return []
    
    def extract_text_from_pdf(self, filepath: str) -> List[str]:
        """Extract text from PDF, page by page with error handling"""
        try:
            text_chunks = []
            with open(filepath, 'rb') as file:
                # Use strict=False to handle malformed PDFs
                pdf_reader = PyPDF2.PdfReader(file, strict=False)
                
                for page_num in range(len(pdf_reader.pages)):
                    try:
                        page = pdf_reader.pages[page_num]
                        text = page.extract_text()
                        if text and text.strip():
                            text_chunks.append(text)
                    except Exception as page_error:
                        # Skip problematic pages but continue processing
                        print(f"  Skipping page {page_num + 1} in {os.path.basename(filepath)}: {str(page_error)[:50]}")
                        continue
                        
            return text_chunks
        except Exception as e:
            print(f"Error reading PDF {filepath}: {str(e)[:100]}")
            return []
    
    def get_page_count(self, filepath: str) -> int:
        """Get the number of pages in a document"""
        try:
            if filepath.endswith('.pdf'):
                with open(filepath, 'rb') as file:
                    pdf_reader = PyPDF2.PdfReader(file, strict=False)
                    return len(pdf_reader.pages)
            elif filepath.endswith('.docx'):
                # For Word docs, estimate based on content
                pages = self.extract_text_from_docx(filepath)
                return len(pages)
            elif filepath.endswith('.doc'):
                # Skip old .doc format
                return 0
            return 0
        except Exception as e:
            print(f"Error counting pages in {filepath}: {str(e)[:50]}")
            return 0
    
    def create_overlapping_chunks(self, text: str, chunk_size=500, overlap=100) -> List[str]:
        """Create overlapping text chunks from a page"""
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), chunk_size - overlap):
            chunk = ' '.join(words[i:i + chunk_size])
            if chunk.strip():
                chunks.append(chunk)
            
            if i + chunk_size >= len(words):
                break
        
        return chunks if chunks else [text]
    
    def index_document(self, filepath: str):
        """Index a single document with vector embeddings"""
        print(f"Processing: {os.path.basename(filepath)}")
        
        try:
            # Get file metadata
            file_stats = os.stat(filepath)
            modified_date = datetime.fromtimestamp(file_stats.st_mtime)
            created_date = datetime.fromtimestamp(file_stats.st_ctime)
            
            # Extract text based on file type
            if filepath.endswith('.pdf'):
                pages = self.extract_text_from_pdf(filepath)
            elif filepath.endswith('.docx'):
                pages = self.extract_text_from_docx(filepath)
            elif filepath.endswith('.doc'):
                print(f"  Skipping old .doc format: {os.path.basename(filepath)}")
                return
            else:
                return
            
            # Skip if no pages were extracted
            if not pages:
                print(f"  No text extracted from {os.path.basename(filepath)}")
                return
            
            # Store total page count
            total_pages = len(pages)
            
            # Process each page with overlapping chunks
            for page_num, page_text in enumerate(pages, 1):
                chunks = self.create_overlapping_chunks(page_text)
                
                for chunk_num, chunk in enumerate(chunks, 1):
                    # Generate embedding
                    embedding = self.model.encode(chunk)
                    
                    # Store document metadata
                    doc_metadata = {
                        'filepath': filepath,
                        'filename': os.path.basename(filepath),
                        'page': page_num,
                        'total_pages': total_pages,
                        'chunk': chunk_num,
                        'text': chunk[:500],  # Store preview
                        'modified_date': modified_date.isoformat(),
                        'created_date': created_date.isoformat(),
                        'full_text': chunk
                    }
                    
                    self.documents.append(doc_metadata)
                    self.embeddings.append(embedding)
                    
        except Exception as e:
            print(f"  Error processing {filepath}: {str(e)[:100]}")
    
    def index_directory(self, directory_path: str, extensions=['.pdf', '.docx'],
                        modified_after=None, modified_before=None,
                        created_after=None, created_before=None,
                        min_pages=None, max_pages=None,
                        use_cache=True) -> bool:
        """
        Index all documents in a directory with optional filters
        
        Args:
            directory_path: Path to directory to scan
            extensions: List of file extensions to include (default: ['.pdf', '.docx'])
            modified_after: Only index files modified after this date (ISO format: 'YYYY-MM-DD')
            modified_before: Only index files modified before this date (ISO format: 'YYYY-MM-DD')
            created_after: Only index files created after this date (ISO format: 'YYYY-MM-DD')
            created_before: Only index files created before this date (ISO format: 'YYYY-MM-DD')
            min_pages: Minimum number of pages a document must have
            max_pages: Maximum number of pages a document can have
            use_cache: Whether to use cached index if available
        
        Returns:
            True if indexing completed, False if cache was used
        """
        # Generate cache key
        cache_key = self._generate_cache_key(
            directory_path, extensions, modified_after, modified_before,
            created_after, created_before, min_pages, max_pages
        )
        cache_path = self._get_cache_path(cache_key)
        
        # Check if cache exists
        if use_cache and os.path.exists(cache_path):
            metadata = self._load_cache_metadata(cache_key)
            print(f"\n{'='*60}")
            print("CACHE FOUND!")
            print(f"{'='*60}")
            if metadata:
                print(f"Cache created: {metadata['created_at']}")
                print(f"Parameters: {json.dumps(metadata['parameters'], indent=2, ensure_ascii=False)}")
            print(f"{'='*60}")
            
            response = input("\nUse cached index? (yes/no) [default: yes]: ").strip().lower()
            if response in ['', 'y', 'yes']:
                print("Loading cached index...")
                return self._load_from_cache(cache_path)
            else:
                print("Scanning and indexing from scratch...\n")
        
        # Perform indexing
        directory = Path(directory_path)
        print(f"Scanning directory: {directory_path}")
        print(f"Note: Skipping old .doc files (only .docx supported)")
        
        # Convert date strings to datetime objects
        modified_after_dt = datetime.fromisoformat(modified_after) if modified_after else None
        modified_before_dt = datetime.fromisoformat(modified_before) if modified_before else None
        created_after_dt = datetime.fromisoformat(created_after) if created_after else None
        created_before_dt = datetime.fromisoformat(created_before) if created_before else None
        
        total_indexed = 0
        total_skipped = 0
        
        for ext in extensions:
            files = list(directory.rglob(f'*{ext}'))
            print(f"Found {len(files)} {ext} files")
            
            for filepath in files:
                try:
                    file_stats = os.stat(filepath)
                    
                    # Check modified date filter
                    if modified_after_dt or modified_before_dt:
                        file_modified = datetime.fromtimestamp(file_stats.st_mtime)
                        
                        if modified_after_dt and file_modified < modified_after_dt:
                            total_skipped += 1
                            continue
                        if modified_before_dt and file_modified > modified_before_dt:
                            total_skipped += 1
                            continue
                    
                    # Check created date filter
                    if created_after_dt or created_before_dt:
                        file_created = datetime.fromtimestamp(file_stats.st_ctime)
                        
                        if created_after_dt and file_created < created_after_dt:
                            total_skipped += 1
                            continue
                        if created_before_dt and file_created > created_before_dt:
                            total_skipped += 1
                            continue
                    
                    # Check page count filter (need to count pages first)
                    if min_pages or max_pages:
                        page_count = self.get_page_count(str(filepath))
                        if page_count == 0:  # Skip if we couldn't count
                            total_skipped += 1
                            continue
                        if min_pages and page_count < min_pages:
                            total_skipped += 1
                            continue
                        if max_pages and page_count > max_pages:
                            total_skipped += 1
                            continue
                    
                    self.index_document(str(filepath))
                    total_indexed += 1
                    
                except Exception as e:
                    print(f"Skipping {filepath}: {str(e)[:50]}")
                    total_skipped += 1
                    continue
        
        print(f"\n{'='*60}")
        print(f"Indexing complete!")
        print(f"Total documents indexed: {total_indexed}")
        print(f"Total documents skipped: {total_skipped}")
        print(f"Total chunks created: {len(self.documents)}")
        print(f"{'='*60}")
        
        # Save to cache
        self._save_to_cache(cache_path)
        self._save_cache_metadata(cache_key, {
            'directory': str(directory_path),
            'extensions': extensions,
            'modified_after': modified_after,
            'modified_before': modified_before,
            'created_after': created_after,
            'created_before': created_before,
            'min_pages': min_pages,
            'max_pages': max_pages,
            'model': self.model_name,
            'total_documents': total_indexed,
            'total_chunks': len(self.documents)
        })
        
        return True
    
    def _save_to_cache(self, cache_path: str):
        """Save index to cache"""
        cache_data = {
            'documents': self.documents,
            'embeddings': [emb.tolist() for emb in self.embeddings],
            'model_name': self.model_name
        }
        
        with open(cache_path, 'w', encoding='utf-8') as f:
            json.dump(cache_data, f, ensure_ascii=False)
        
        print(f"Index cached to {cache_path}")
    
    def _load_from_cache(self, cache_path: str) -> bool:
        """Load index from cache"""
        try:
            with open(cache_path, 'r', encoding='utf-8') as f:
                cache_data = json.load(f)
            
            self.documents = cache_data['documents']
            self.embeddings = [np.array(emb) for emb in cache_data['embeddings']]
            
            # Check if model matches
            saved_model = cache_data.get('model_name', 'unknown')
            if saved_model != self.model_name:
                print(f"WARNING: Cache was created with '{saved_model}' but you're using '{self.model_name}'")
                print("Consider re-indexing for better results.")
            
            print(f"Loaded cache with {len(self.documents)} document chunks")
            return False  # Cache was used
        except Exception as e:
            print(f"Error loading cache: {e}")
            return True  # Need to re-index
    
    def search(self, query: str, top_k=10, modified_after=None, modified_before=None,
               created_after=None, created_before=None) -> List[Dict]:
        """
        Search for documents similar to the query
        
        Args:
            query: Search query text
            top_k: Number of results to return
            modified_after: Only return files modified after this date (ISO format: 'YYYY-MM-DD')
            modified_before: Only return files modified before this date (ISO format: 'YYYY-MM-DD')
            created_after: Only return files created after this date (ISO format: 'YYYY-MM-DD')
            created_before: Only return files created before this date (ISO format: 'YYYY-MM-DD')
        """
        if not self.embeddings:
            print("Index is empty. Please index documents first.")
            return []
        
        # Generate query embedding
        query_embedding = self.model.encode(query)
        
        # Calculate cosine similarity with all documents
        similarities = []
        for idx, doc_embedding in enumerate(self.embeddings):
            similarity = np.dot(query_embedding, doc_embedding) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(doc_embedding)
            )
            similarities.append((idx, similarity))
        
        # Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        # Filter by date if specified
        results = []
        for idx, score in similarities[:top_k * 3]:  # Get more results for filtering
            doc = self.documents[idx].copy()
            doc['relevance_score'] = float(score)
            
            # Apply modified date filters
            if modified_after or modified_before:
                doc_modified = datetime.fromisoformat(doc['modified_date'])
                
                if modified_after:
                    if doc_modified < datetime.fromisoformat(modified_after):
                        continue
                
                if modified_before:
                    if doc_modified > datetime.fromisoformat(modified_before):
                        continue
            
            # Apply created date filters
            if created_after or created_before:
                doc_created = datetime.fromisoformat(doc['created_date'])
                
                if created_after:
                    if doc_created < datetime.fromisoformat(created_after):
                        continue
                
                if created_before:
                    if doc_created > datetime.fromisoformat(created_before):
                        continue
            
            results.append(doc)
            
            if len(results) >= top_k:
                break
        
        return results
    
    def print_results(self, results: List[Dict]):
        """Pretty print search results"""
        if not results:
            print("\nNo results found.")
            return
        
        print(f"\n{'='*80}")
        print(f"Found {len(results)} relevant documents:")
        print(f"{'='*80}\n")
        
        for i, result in enumerate(results, 1):
            print(f"{i}. {result['filename']} (Page {result['page']}/{result['total_pages']}, Chunk {result['chunk']})")
            print(f"   Relevance: {result['relevance_score']:.4f}")
            print(f"   Modified: {result['modified_date'][:10]}")
            print(f"   Created: {result['created_date'][:10]}")
            print(f"   Preview: {result['text'][:200]}...")
            print(f"   Path: {result['filepath']}")
            print()
    
    def interactive_search(self):
        """Interactive search loop"""
        print(f"\n{'='*80}")
        print("INTERACTIVE SEARCH MODE")
        print(f"{'='*80}")
        print("Enter your search queries below.")
        print("Type '\\exit' to quit.")
        print(f"{'='*80}\n")
        
        while True:
            try:
                query = input("Search query: ").strip()
                
                if query.lower() == '\\exit':
                    print("\nExiting search mode. Goodbye!")
                    break
                
                if not query:
                    print("Please enter a search query.\n")
                    continue
                
                # Perform search
                print(f"\nSearching for: '{query}'...")
                results = self.search(query=query, top_k=10)
                self.print_results(results)
                
            except KeyboardInterrupt:
                print("\n\nExiting search mode. Goodbye!")
                break
            except Exception as e:
                print(f"\nError during search: {e}\n")


def main():
    """Main function to run the document search system"""
    print("="*80)
    print("DOCUMENT SEARCH SYSTEM")
    print("="*80)
    
    # Initialize the search system with multilingual model for Persian support
    search_system = DocumentSearchSystem(
        cache_dir='document_cache',
        model_name='paraphrase-multilingual-mpnet-base-v2'  # Best for Persian
    )
    
    # Get directory to index
    print("\n" + "="*80)
    print("STEP 1: INDEX DOCUMENTS")
    print("="*80)
    
    directory_path = input("\nEnter directory path to scan [default: Downloads/Documents]: ").strip()
    if not directory_path:
        directory_path = os.path.join(os.path.expanduser("~"), "Downloads", "Documents")
    
    # Optional: Get filters
    print("\nOptional filters (press Enter to skip):")
    modified_after = input("Modified after (YYYY-MM-DD): ").strip() or None
    modified_before = input("Modified before (YYYY-MM-DD): ").strip() or None
    created_after = input("Created after (YYYY-MM-DD): ").strip() or None
    created_before = input("Created before (YYYY-MM-DD): ").strip() or None
    
    min_pages_input = input("Minimum pages: ").strip()
    min_pages = int(min_pages_input) if min_pages_input else None
    
    max_pages_input = input("Maximum pages: ").strip()
    max_pages = int(max_pages_input) if max_pages_input else None
    
    # Index documents
    print("\n" + "="*80)
    search_system.index_directory(
        directory_path=directory_path,
        extensions=['.pdf', '.docx'],
        modified_after=modified_after,
        modified_before=modified_before,
        created_after=created_after,
        created_before=created_before,
        min_pages=min_pages,
        max_pages=max_pages,
        use_cache=True
    )
    
    # Start interactive search
    search_system.interactive_search()


if __name__ == "__main__":
    main()