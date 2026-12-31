"""Optional per-image features kept separate from SigLIP 2 embeddings.

People counts, colour descriptors and scene/location clusters are stored in
``<index_root>/features`` and never modify ``index.npz`` or its cache.
"""
