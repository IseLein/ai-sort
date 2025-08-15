# AI Sort Project - Claude Context

## Project Overview
An experimental ML project exploring different neural network architectures for learning to sort numerical sequences. This serves as a hands-on research project to understand sequence-to-sequence models and permutation learning.

## Current Status
- ✅ **Project Structure**: Complete with proper Python packaging
- ✅ **Data Generation**: Working SortingDataGenerator with duplicate/no-duplicate modes
- ✅ **Environment Setup**: uv-managed virtual environment with PyTorch 2.8.0
- 🔄 **Next Steps**: Create PyTorch Dataset classes → Implement Pointer Networks

## Key Insights & Decisions

### Duplicates vs No-Duplicates Discussion
Important realization: Both duplicate and no-duplicate modes are **permutation problems** requiring the same value comparison learning. The distinction is:
- **No Duplicates**: 1:1 element-to-position mapping (simpler optimization)
- **With Duplicates**: Many-to-many mapping with positional ambiguity (harder but same core learning)

Both require internalizing comparison functions (`a < b`), not fundamentally different problem types.

### Architecture Plan
1. **Pointer Networks** (primary) - designed for permutation problems
2. **Transformer** (comparison) - modern attention-based approach
3. **Others** (future): Seq2Seq, GNN, Set2Set (documented in models.md)

## Environment Setup

### Virtual Environment (uv-managed)
```bash
# Create and activate
uv venv ai-sort-env
source ai-sort-env/bin/activate  # Linux/Mac

# Install dependencies (already done)
uv pip install -r requirements.txt
```

### Dependencies
- PyTorch 2.8.0 (primary ML framework)
- NumPy, Matplotlib (data & visualization)
- Jupyter, TensorBoard (experimentation & monitoring)
- tqdm (progress tracking)

## Data Generation

### Core Class: `SortingDataGenerator`
```python
from src.data.generator import SortingDataGenerator

# Default: no duplicates
generator = SortingDataGenerator(
    min_length=3, max_length=10,
    min_value=1, max_value=100,
    allow_duplicates=False  # default
)

# With duplicates
generator = SortingDataGenerator(allow_duplicates=True)
```

### Testing
```bash
python test_data_generator.py  # Verify both modes work correctly
```

## File Structure
```
ai-sort/
├── src/
│   ├── models/          # Neural architectures (TODO)
│   ├── data/           # ✅ Data generation utilities
│   ├── training/       # Training loops (TODO)
│   └── utils/          # Helper functions (TODO)
├── experiments/        # Experiment configs (TODO)
├── notebooks/         # Jupyter exploration (TODO)
├── models.md          # ✅ Architecture documentation
├── test_data_generator.py  # ✅ Data generation tests
└── requirements.txt   # ✅ Dependencies
```

## Model Size Estimates
- **Small Model** (seq ≤ 10): ~210K parameters (<1MB)
- **Medium Model** (seq ≤ 20): ~500K-1M parameters (2-4MB)
- **Training**: 10K-100K examples, minutes to hours

## Next Implementation Steps
1. **PyTorch Dataset Classes**: Handle batching, padding, data loading
2. **Pointer Networks**: Attention-based encoder-decoder with pointer mechanism
3. **Training Loop**: Loss functions, optimization, metrics
4. **Evaluation**: Accuracy, generalization testing

## Development Notes
- Using **uv** for faster dependency management
- **Git repo** initialized with proper .gitignore
- **Learning output style** active for collaborative development
- Target: Move to GPU-enabled desktop for training

## Commands for New Environment
```bash
# Clone and setup
git clone <repo-url> ai-sort
cd ai-sort
uv venv ai-sort-env
source ai-sort-env/bin/activate
uv pip install -r requirements.txt

# Test data generation
python test_data_generator.py

# Start development
# Continue from PyTorch Dataset implementation
```