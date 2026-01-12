import torch
import torch.nn as nn
from transformers import T5Tokenizer, T5EncoderModel


class T5TextEncoder(nn.Module):
    """
    T5-based text encoder for SAT-DCGAN.

    - Uses pretrained T5 tokenizer and encoder
    - Converts text captions into fixed-length embeddings
    - Designed only for feature extraction (no fine-tuning by default)
    """

    def __init__(
        self,
        model_name: str = "t5-small",
        max_length: int = 64,
        device: str = "cpu",
        trainable: bool = False,
    ):
        """
        Args:
            model_name (str): T5 model variant (default: t5-small)
            max_length (int): Maximum token length
            device (str): 'cpu' or 'cuda'
            trainable (bool): If False, encoder weights are frozen
        """
        super().__init__()

        self.device = device
        self.max_length = max_length

        self.tokenizer = T5Tokenizer.from_pretrained(model_name)
        self.encoder = T5EncoderModel.from_pretrained(model_name)

        if not trainable:
            for param in self.encoder.parameters():
                param.requires_grad = False

        self.encoder.to(self.device)

    def forward(self, captions):
        """
        Args:
            captions (list[str] or str): Input text captions

        Returns:
            torch.Tensor: Text embeddings of shape [B, D]
        """
        if isinstance(captions, str):
            captions = [captions]

        tokens = self.tokenizer(
            captions,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        input_ids = tokens.input_ids.to(self.device)
        attention_mask = tokens.attention_mask.to(self.device)

        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        # Mean pooling over token dimension
        embeddings = outputs.last_hidden_state.mean(dim=1)

        return embeddings
