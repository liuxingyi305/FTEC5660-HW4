# FTEC5660 Homework 4 – RAG over Company Reports

## 1. Project Overview

This project implements a Retrieval-Augmented Generation (RAG) system for answering questions based on company reports in HTML format.

The system processes financial reports, converts tables into searchable text, splits documents into chunks, retrieves relevant evidence, and uses a large language model (LLM) to generate answers.

A key design objective is to distinguish between answerable and unanswerable questions rather than generating unsupported answers.

## 2. Main Components

The implementation covers the main tasks in the assignment:

- **Task 1.1 – Table Processing:** Converts HTML tables into text while preserving captions, row labels, column headers, and cell values.
- **Task 1.2 – Document Chunking:** Extracts relevant document content and metadata, then splits documents into manageable chunks.
- **Task 2.1 – Index Construction and Retrieval:** Builds a BM25-based retrieval index and retrieves relevant document chunks.
- **Task 2.2 – Query Parsing:** Uses an LLM to identify relevant companies, fiscal years, and document types from questions.
- **Task 2.3 – Retrieval Evaluation:** Evaluates whether the retrieved top-five chunks contain the required evidence.
- **Task 3 – Unanswerable Question Handling:** Uses an LLM-based evidence verification step to determine whether the retrieved passages sufficiently support the question. Unsupported questions are rejected by returning an empty list.
- **Task 4 – Answer Generation:** Uses the provided answer-generation component to produce answers from retrieved evidence.

## 3. Requirements

The project was tested with:

- Python 3.13.15
- DeepSeek V4 Flash API
- Dependencies listed in `requirements.txt`

## 4. Installation

Clone the repository and enter the project directory:

```bash
git clone https://github.com/liuxingyi305/FTEC5660-HW4.git
cd FTEC5660-HW4
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## 5. API Configuration

The system requires a DeepSeek API key.

Create a `.env` file in the project root directory:

```env
DEEPSEEK_API_KEY=your_api_key_here
```

Replace the placeholder with your own API key.

The project uses `python-dotenv` to load the environment variable.

**Important:** Do not commit the `.env` file or expose your API key.

## 6. Dataset Structure

The public test dataset has the following structure:

```text
public_test/
├── corpus/
│   ├── doc_001.html
│   ├── doc_002.html
│   └── ...
├── questions.json
├── docs.json
├── tables.json
└── ground_truth.json
```

- `corpus/` contains the HTML company reports.
- `questions.json` contains the evaluation questions.
- `docs.json` contains document metadata.
- `tables.json` contains table-related evaluation information.
- `ground_truth.json` contains the reference answers.

Some evaluation files may not be available in other datasets. The program loads optional JSON files when they are present.

## 7. Running the System

Run the program using:

```bash
python hw4.py --data-folder public_test --output results.csv
```

The program reads the dataset from the specified folder and writes the generated answers and evaluation results to `results.csv`.

The dataset folder and output file can also be customized:

```bash
python hw4.py --data-folder <DATA_FOLDER> --output <OUTPUT_FILE>
```

## 8. Retrieval and Evidence Verification

The retrieval component uses BM25 ranking with token normalization and morphological expansion.

Company names, fiscal years, and document types are used to filter candidate documents where appropriate. The system retrieves up to five relevant chunks for each question.

For unanswerable-question handling, an LLM-based verification step checks whether the retrieved passages provide sufficient evidence. The verification considers:

- Whether the evidence refers to the requested company or companies.
- Whether the requested metric is explicitly present.
- Whether the value is associated with the requested fiscal year or reporting date.
- Whether historical actual figures are distinguished from forecasts and estimates.
- Whether evidence is available for every company in a comparison question.

If the evidence is insufficient, the retrieval component returns an empty list rather than relying on unsupported information.

## 9. Public Test Results

The following results were obtained on the public test dataset, which contains 40 documents and 60 questions.

| Task | Public Test Result |
|---|---:|
| Task 1.1 – Table Processing | 100.0% |
| Task 1.2 – Document Chunking | 100.0% |
| Task 2.1 – Valid Non-empty Retrieval | 100.0% |
| Task 2.2 – Query Parsing | 95.0% |
| Task 2.3 – Recall@5 | 100.0% |
| Task 3 – Answerable Questions Retained | 100.0% |
| Task 3 – Unanswerable Questions Rejected | 92.9% |
| Task 4 – Answer Accuracy | 95.0% |

The estimated public-test score was **72.79/75**.

These results are based on the public test dataset and do not represent the final grade. Performance on the private evaluation dataset may differ.

## 10. Notes and Limitations

- Retrieval quality depends on the information available in the source documents.
- LLM-based query parsing and evidence verification may occasionally produce incorrect decisions.
- When multiple relevant figures appear in a report, the answer-generation component may still select an incorrect figure.
- Public-test performance does not guarantee the same performance on the unseen private dataset.
- 
## 11. System Pipeline

The system follows this workflow:

```mermaid
flowchart TD
    A[HTML Company Reports] --> B[Table-to-Text Conversion]
    B --> C[Document Chunking and Metadata Extraction]
    C --> D[BM25 Index Construction]
    E[User Question] --> F[LLM-based Query Parsing]
    F --> G[Company, Year and Document Type Filtering]
    D --> G
    G --> H[Top-5 Evidence Retrieval]
    H --> I[LLM-based Evidence Verification]
    I -->|Sufficient Evidence| J[Answer Generation]
    I -->|Insufficient Evidence| K[Return Empty List]
    J --> L[Final Answer]
```

The pipeline combines document preprocessing, lexical retrieval, metadata filtering, evidence verification, and answer generation. The evidence verification step helps prevent the system from answering questions when the retrieved documents do not contain sufficient information.

## 12. Task 5 – Controlled Experiment

A controlled experiment was conducted to examine the effect of evidence verification prompt design.

The experiment started with the original verification prompt. I then modified only the prompt instructions while keeping the retrieval method, dataset, model configuration, and other components unchanged.

The revised prompt placed greater emphasis on:

- Matching the requested company and financial metric.
- Checking whether the evidence explicitly supports the requested fiscal year.
- Distinguishing historical actual figures from forecasts and estimates.
- Ensuring that all companies in a comparison question are supported by evidence.

### Experimental Results

The experiment was evaluated using the public test dataset.

| Metric | Before Improvement | After Improvement |
|---|---:|---:|
| Answerable questions retained | 100.0% | 100.0% |
| Unanswerable questions rejected | 71.4% | 92.9% |
| Retrieval Recall@5 | 100.0% | 100.0% |

Only the evidence verification prompt was changed in this experiment.

## 13. Experimental Analysis

The results show that improving the verification prompt increased the rejection rate for unanswerable questions from 71.4% to 92.9%, while maintaining a 100% retention rate for answerable questions.

Recall@5 also remained at 100%, suggesting that the improvement came from more careful evidence verification rather than changes to the retrieval process.

This experiment demonstrates that prompt design can affect the reliability of a RAG system. However, the experiment only evaluates one component of the system. Further experiments with different retrieval strategies would be needed to provide a more comprehensive comparison.

The reported results are based on the public test dataset and may differ on the private evaluation dataset.
