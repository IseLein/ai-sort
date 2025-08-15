"""
Data generation utilities for creating sorting training examples.
"""
import numpy as np
import torch
from typing import List, Tuple, Optional
import random


class SortingDataGenerator:
    """Generates random sequences and their sorted counterparts for training."""

    def __init__(
        self,
        min_length: int = 3,
        max_length: int = 10,
        min_value: int = 1,
        max_value: int = 100,
        allow_duplicates: bool = False,
        seed: Optional[int] = None
    ):
        """
        Initialize the data generator.

        Args:
            min_length: Minimum sequence length
            max_length: Maximum sequence length
            min_value: Minimum number value
            max_value: Maximum number value
            allow_duplicates: whether each list could contain duplicates
            seed: Random seed for reproducibility
        """
        self.min_length = min_length
        self.max_length = max_length
        self.min_value = min_value
        self.max_value = max_value
        self.allow_duplicates = allow_duplicates

        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)
            random.seed(seed)

    def generate_sequence(self, length: Optional[int] = None) -> List[int]:
        """Generate a single random sequence."""
        if length is None:
            length = np.random.randint(self.min_length, self.max_length + 1)

        a = np.arange(self.min_value, self.max_value + 1)
        return np.random.choice(a, length, replace=self.allow_duplicates).tolist()

    def generate_batch(self, batch_size: int) -> Tuple[List[List[int]], List[List[int]]]:
        """Generate a batch of unsorted and sorted sequence pairs."""
        unsorted_sequences = []
        sorted_sequences = []

        for _ in range(batch_size):
            unsorted = self.generate_sequence()
            sorted_seq = sorted(unsorted)

            unsorted_sequences.append(unsorted)
            sorted_sequences.append(sorted_seq)

        return unsorted_sequences, sorted_sequences

    def generate_dataset(self, num_samples: int) -> Tuple[List[List[int]], List[List[int]]]:
        """Generate a complete dataset of specified size."""
        return self.generate_batch(num_samples)


def pad_sequences(sequences: List[List[int]], pad_value: int = 0) -> torch.Tensor:
    """Pad sequences to same length for batch processing."""
    max_length = max(len(seq) for seq in sequences)

    padded = []
    for seq in sequences:
        padded_seq = seq + [pad_value] * (max_length - len(seq))
        padded.append(padded_seq)

    return torch.tensor(padded, dtype=torch.long)


def create_attention_mask(sequences: List[List[int]], pad_value: int = 0) -> torch.Tensor:
    """Create attention mask to ignore padded positions."""
    padded_tensor = pad_sequences(sequences, pad_value)
    return (padded_tensor != pad_value).float()
