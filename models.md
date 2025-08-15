# Neural Network Architectures for Number Sorting

## Primary Architectures (Implementation Order)

### 1. Pointer Networks
**Best suited for this problem** - specifically designed for permutation tasks.

- **Architecture**: Attention-based encoder-decoder that outputs pointers to input positions
- **How it works**: Instead of generating new tokens, it points to existing input elements in sorted order
- **Advantages**: 
  - Guarantees valid permutations (no duplicates/missing numbers)
  - Naturally handles variable-length sequences
  - Learns to "point" rather than generate, perfect for sorting
- **Key insight**: Learns comparison patterns through attention mechanisms
- **Implementation approach**: PyTorch with custom attention layers

### 2. Transformer Architecture
**Modern approach** - leverages self-attention for global sequence understanding.

- **Architecture**: Self-attention mechanisms to understand relationships between all numbers
- **How it works**: Processes entire sequence in parallel, learns positional relationships
- **Advantages**:
  - Parallel processing (faster training)
  - Captures global dependencies well
  - Can handle long sequences effectively
- **Challenges**: May need special loss functions to handle permutation constraints
- **Implementation approach**: Standard transformer with sequence-to-sequence setup

## Others (Future Exploration)

### 3. Sequence-to-Sequence (Seq2Seq) with Attention
- **Architecture**: Encoder-decoder with attention mechanisms
- **Best for**: Variable-length sequences, learning algorithmic patterns
- **Challenge**: Might struggle with exact permutations, could generate invalid outputs
- **Use case**: Good baseline to compare against more specialized architectures

### 4. Graph Neural Networks (GNN)
- **Architecture**: Models numbers as nodes with comparison relationships as edges
- **Best for**: Learning comparison-based sorting algorithms explicitly
- **Interesting angle**: Could potentially learn bubble sort, quicksort-like patterns
- **Challenge**: More complex to implement and reason about

### 5. Set2Set Networks
- **Architecture**: Treats input as unordered set, outputs ordered sequence
- **Best for**: Handling the permutation-invariant nature of the input
- **Key insight**: Explicitly designed for set-based problems
- **Research interest**: Less common but theoretically elegant approach

## Research Questions to Explore
- How do different architectures handle varying sequence lengths?
- Which models generalize better to unseen number ranges?
- Can we visualize what "comparison patterns" each model learns?
- How do training data size requirements differ across architectures?