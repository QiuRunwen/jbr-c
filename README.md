# Joint-Based Retriever for Context-level RAG (JBR-C)


## Project Structure

```
conf/    # Config of exp.py
data/    # Datasets downloaded from various repositories
model/   # Different retriever backbone models and LLM generators
output/    # Output by running the code in `src`
src/
    ann_indexs.py # approximate nearest neighbor index.
    data.py    # Load, preprocess, and describe the datasets. Unified data interface for experiment
    download.py    # Download model and data
    eval.py    # Evaluator of retriever and generator
    exp.py    # Main experiment.
    losses.py  # loss function in training
    preprocessing.py  # prepare the training data
    rag_generator.py # generator
    rag_model.py # the RAG pipeline
    rag_retreiver.py # backbone embedding model
    util.py    # common utility functions
test/    # test the core functions in `src`
```

## Environment

Linux

### Python

3.12.9

```bash
pip3 install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu129
pip3 install uv==0.8.16
uv pip install -r ./requirements.txt
```

## Experiment

### Step1: download model and data

```bash
cd src
# export HF_TOKEN= 
python donwload.py
```

### Step2: run main experiment

```bash
python exp.py ../conf/jbrv.yaml
```

