"""
Test script to verify our data generator works correctly.
"""
from src.data.generator import SortingDataGenerator

def test_no_duplicates():
    """Test default behavior (no duplicates)."""
    print("=== Testing NO DUPLICATES (default) ===")
    generator = SortingDataGenerator(
        min_length=5, 
        max_length=8, 
        min_value=1, 
        max_value=20, 
        seed=42
    )
    
    for i in range(5):
        sequence = generator.generate_sequence()
        sorted_seq = sorted(sequence)
        has_duplicates = len(sequence) != len(set(sequence))
        
        print(f"Sequence {i+1}: {sequence}")
        print(f"  Sorted: {sorted_seq}")
        print(f"  Has duplicates: {has_duplicates}")
        print()

def test_with_duplicates():
    """Test with duplicates allowed."""
    print("=== Testing WITH DUPLICATES ===")
    generator = SortingDataGenerator(
        min_length=5, 
        max_length=8, 
        min_value=1, 
        max_value=10,  # Smaller range to force duplicates
        allow_duplicates=True,
        seed=42
    )
    
    for i in range(5):
        sequence = generator.generate_sequence()
        sorted_seq = sorted(sequence)
        has_duplicates = len(sequence) != len(set(sequence))
        
        print(f"Sequence {i+1}: {sequence}")
        print(f"  Sorted: {sorted_seq}")
        print(f"  Has duplicates: {has_duplicates}")
        print()

def test_batch_generation():
    """Test batch generation."""
    print("=== Testing BATCH GENERATION ===")
    generator = SortingDataGenerator(min_length=3, max_length=6, seed=42)
    
    unsorted_batch, sorted_batch = generator.generate_batch(3)
    
    for i, (unsorted, sorted_seq) in enumerate(zip(unsorted_batch, sorted_batch)):
        print(f"Pair {i+1}: {unsorted} → {sorted_seq}")

if __name__ == "__main__":
    test_no_duplicates()
    test_with_duplicates()
    test_batch_generation()