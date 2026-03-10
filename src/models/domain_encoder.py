"""
Domain Encoder: Learned Domain Embeddings
Creates rich representations of operational domains
"""
import torch
import torch.nn as nn

class DomainEncoder(nn.Module):
    """
    Domain embedding layer
    Converts domain ID (0=source, 1=target) into a learned vector
    """
    
    def __init__(self, num_domains=2, embed_dim=16):
        super().__init__()
        self.num_domains = num_domains
        self.embed_dim = embed_dim
        
        # Only create embedding if dimension > 0
        if embed_dim > 0:
            self.embedding = nn.Embedding(
                num_embeddings=num_domains,
                embedding_dim=embed_dim
            )
            # Initialize with small random values
            nn.init.normal_(self.embedding.weight, mean=0, std=0.01)
        else:
            self.embedding = None
        
    def forward(self, domain_id):
        # Ensure domain_id is Long tensor
        if domain_id.dtype != torch.long:
            domain_id = domain_id.long()
        
        if self.embed_dim > 0:
            return self.embedding(domain_id)
        else:
            # Return empty tensor [batch_size, 0] for concatenation compatibility
            return torch.zeros(domain_id.size(0), 0, device=domain_id.device)
            
    def get_domain_vectors(self):
        if self.embed_dim > 0:
            with torch.no_grad():
                source_vec = self.embedding(torch.tensor(0))
                target_vec = self.embedding(torch.tensor(1))
            return source_vec, target_vec
        return None, None
