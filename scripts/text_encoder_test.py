from models.text_encoder import T5TextEncoder

encoder = T5TextEncoder(device="cpu")
emb = encoder("a small yellow bird with black wings")

print("Embedding shape:", emb.shape)
