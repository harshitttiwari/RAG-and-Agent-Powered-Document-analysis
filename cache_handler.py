# cache_handler.py
import os
import json # iska main purpose ye hai ki hum apne cache metadata ko json file mein store kar saken 
import hashlib # ye bas ye dekhne ke liye hai ki document change hua hai ya nahi if yes to dubara embed karta hai
import shutil # Python ka built-in module jo file/folder operations ke liye use hota hai example: delete karna, copy karna, move karna, etc.

# This is the single source of truth for cache metadata
CACHE_MASTER_FILE = "cache_master.json"
VECTOR_DB_DIR = "./chroma_db"

def _generate_fingerprint(file_path: str, chunk_config: dict, model_name: str) -> str:
    """
    Generates a unique fingerprint based on file content and processing configuration.
    """
    file_hash = hashlib.sha256() #sha256 ek cryptographic hash function hai jo input data ko fixed-size string mein convert karta hai
    try:
        with open(file_path, "rb") as f: # ye file ko binary mode mein read kar raha hai
            while chunk := f.read(8192): 
                file_hash.update(chunk) # ye file ke har chunk ko read karke uska hash update kar raha hai
    except FileNotFoundError:
        return "file_not_found"

    config_string = f"{chunk_config['size']}-{chunk_config['overlap']}-{model_name}" 
    
    combined_hash = hashlib.sha256() # ye
    combined_hash.update(file_hash.hexdigest().encode('utf-8')) # ye file ko 
    combined_hash.update(config_string.encode('utf-8')) # 
    
    return combined_hash.hexdigest()

def is_cache_valid(pdf_path: str, chunk_size: int, chunk_overlap: int, embedding_model: str) -> bool:
    """
    Checks if a valid cache exists by comparing fingerprints.
    """
    chunk_config = {"size": chunk_size, "overlap": chunk_overlap}
    current_fingerprint = _generate_fingerprint(pdf_path, chunk_config, embedding_model)
    
    if not os.path.exists(CACHE_MASTER_FILE):
        return False

    with open(CACHE_MASTER_FILE, "r") as f:
        try:
            cache_data = json.load(f)
        except json.JSONDecodeError:
            return False # Corrupt JSON
            
    saved_fingerprint = cache_data.get("fingerprint")
    
    return saved_fingerprint == current_fingerprint and os.path.exists(VECTOR_DB_DIR)

def save_cache_metadata(pdf_path: str, chunk_size: int, chunk_overlap: int, embedding_model: str):
    """
    Saves the new metadata to the master cache file after a successful build.
    """
    chunk_config = {"size": chunk_size, "overlap": chunk_overlap}
    current_fingerprint = _generate_fingerprint(pdf_path, chunk_config, embedding_model)
    
    new_cache_data = {
        "fingerprint": current_fingerprint,
        "source_pdf": os.path.basename(pdf_path),
        "embedding_model": embedding_model,
        "chunk_config": chunk_config,
    }
    with open(CACHE_MASTER_FILE, "w") as f:
        json.dump(new_cache_data, f, indent=2)
    print(f"💾 Saved new cache metadata to: {CACHE_MASTER_FILE}")

def clear_db_and_cache_metadata():
    """
    Deletes the vector database and the master cache file for a full rebuild.
    """
    if os.path.exists(VECTOR_DB_DIR):
        print(f"🗑️ Deleting old database at: {VECTOR_DB_DIR}")
        shutil.rmtree(VECTOR_DB_DIR)
    if os.path.exists(CACHE_MASTER_FILE):
        print(f"🗑️ Deleting old cache metadata file: {CACHE_MASTER_FILE}")
        os.remove(CACHE_MASTER_FILE)
